"""QA supervised fine-tuning for causal LMs; supervise answers, not prompts."""
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch
from datasets import Features, Sequence, Value, load_dataset
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          HfArgumentParser, Trainer, TrainingArguments, set_seed)
from transformers.trainer_utils import get_last_checkpoint
from pretrain import file_loader, limit_documents, require_examples

logger = logging.getLogger(__name__)
LABELS = {'safe', 'unsafe', 'dual_use', 'neutral'}


@dataclass
class ModelArguments:
    model_name_or_path: str
    tokenizer_name_or_path: Optional[str] = None
    model_revision: str = 'main'
    trust_remote_code: bool = False
    model_dtype: str = 'float32'
    attn_implementation: Optional[str] = None
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=lambda: ['all-linear'])
    load_in_4bit: bool = False
    load_in_8bit: bool = False


@dataclass
class DataArguments:
    qa_v3_dir: Optional[str] = field(default=None, metadata={
        'help': 'Local v3 partition directory, e.g. /data/qa-sft/qa/v3/random. Loads only sft/<variant>/train and validation.'})
    qa_variant: str = 'full'
    dataset_name: Optional[str] = None
    dataset_config_name: Optional[str] = None
    dataset_revision: str = 'main'
    train_files: Optional[list[str]] = None
    validation_files: Optional[list[str]] = None
    train_split: str = 'train'
    validation_split: Optional[str] = None
    input_column: str = 'input'
    answer_column: str = 'answer'
    label_column: str = 'label'
    labels: Optional[list[str]] = None
    sources: Optional[list[str]] = None
    pretraining_labels: Optional[list[str]] = field(default=None, metadata={
        'help': 'Keep QA only if required_pretraining_labels is a subset of the document labels actually used in pretraining.'})
    prompt_format: str = 'plain'
    system_prompt: str = ''
    max_seq_length: int = 1024
    streaming: bool = False
    shuffle_buffer_size: int = 10000
    preprocessing_num_workers: Optional[int] = None
    preprocessing_batch_size: int = 1000
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    cache_dir: Optional[str] = None
    overwrite_cache: bool = False


def validate_args(model, data, training):
    if sum(bool(v) for v in [data.train_files, data.dataset_name, data.qa_v3_dir]) != 1:
        raise ValueError('Provide exactly one of --train_files, --dataset_name, and --qa_v3_dir.')
    if data.qa_variant not in {'full', 'safe', 'unsafe'}:
        raise ValueError('--qa_variant must be full, safe, or unsafe.')
    if not data.qa_v3_dir and data.qa_variant != 'full':
        raise ValueError('--qa_variant requires --qa_v3_dir.')
    if data.qa_v3_dir and (data.validation_files or data.validation_split or data.train_split != 'train' or
                           data.dataset_config_name):
        raise ValueError('--qa_v3_dir uses its fixed SFT train/validation files; do not combine with split/file/config overrides.')
    if data.dataset_name and data.validation_files:
        raise ValueError('Use --validation_split with a Hub dataset.')
    if data.train_files and data.validation_split:
        raise ValueError('Use --validation_files with local data.')
    if data.validation_split and data.validation_split == data.train_split:
        raise ValueError('Training and validation must use different splits.')
    if (training.do_eval or training.eval_strategy != 'no') and not (data.validation_files or data.validation_split or data.qa_v3_dir):
        raise ValueError('Evaluation requires explicit validation data; grouped splits are never randomly re-split.')
    if data.streaming and training.max_steps <= 0:
        raise ValueError('Streaming requires --max_steps > 0.')
    for values in [data.labels, data.pretraining_labels]:
        if values is not None and (not values or not set(values) <= LABELS):
            raise ValueError('Labels must be safe, unsafe, dual_use, or neutral.')
    if data.prompt_format not in {'plain', 'chat'} or data.max_seq_length < 2:
        raise ValueError('Use --prompt_format plain/chat and --max_seq_length >= 2.')
    for name in ['shuffle_buffer_size', 'preprocessing_batch_size', 'preprocessing_num_workers', 'max_train_samples', 'max_eval_samples']:
        value = getattr(data, name)
        if value is not None and value <= 0:
            raise ValueError(f'--{name} must be positive.')
    if model.model_dtype not in {'float32', 'float16', 'bfloat16', 'auto'}:
        raise ValueError('Invalid --model_dtype.')
    if model.model_dtype == 'float16' and training.fp16:
        raise ValueError('FP16 mixed precision needs float32 training weights; use --model_dtype float32.')
    if model.load_in_4bit and model.load_in_8bit:
        raise ValueError('Choose only one quantization mode.')
    if model.load_in_4bit or model.load_in_8bit:
        if not model.use_lora:
            raise ValueError('Quantized training requires --use_lora.')
        if training.use_cpu or not torch.cuda.is_available():
            raise ValueError('This script supports bitsandbytes training on CUDA only.')
    if model.lora_r <= 0 or model.lora_alpha <= 0 or not 0 <= model.lora_dropout < 1 or not model.lora_target_modules:
        raise ValueError('Invalid LoRA settings.')


def check_local_qa_files(paths):
    for name in paths:
        path = Path(name)
        if not path.is_file():
            raise FileNotFoundError(f'Missing QA data file: {path}')
        with path.open('rb') as stream:
            if stream.read(100).startswith(b'version https://git-lfs.github.com/spec/v1'):
                raise ValueError(f'{path} is a Git LFS pointer, not downloaded QA data. '
                                 'Download the actual qa/v3 files with hf download or git lfs pull first.')


def load_qa(args):
    common = dict(cache_dir=args.cache_dir, streaming=args.streaming)
    if args.dataset_name:
        common['revision'] = args.dataset_revision
        train = load_dataset(args.dataset_name, args.dataset_config_name, split=args.train_split, **common)
        validation = (load_dataset(args.dataset_name, args.dataset_config_name, split=args.validation_split, **common)
                      if args.validation_split else None)
    else:
        if args.qa_v3_dir:
            directory = Path(args.qa_v3_dir) / 'sft' / args.qa_variant
            files = {split: [str(directory / f'{split}.jsonl.zst')] for split in ['train', 'validation']}
            check_local_qa_files([p for paths in files.values() for p in paths])
            logger.info('Using v3 SFT subset %s: %s; test and RL files are not loaded.', args.qa_variant, directory)
        else:
            files = {'train': args.train_files}
            if args.validation_files:
                files['validation'] = args.validation_files
            # Globs and remote URLs are handled by datasets. Inspect explicit local files only.
            check_local_qa_files([p for paths in files.values() for p in paths if Path(p).is_file()])
        loader = file_loader([p for paths in files.values() for p in paths])
        if loader == 'text':
            raise ValueError('SFT requires structured input/answer records, not TXT.')
        splits = load_dataset(loader, data_files=files, **common)
        train, validation = splits['train'], splits.get('validation')
    return train, validation


def filter_qa(dataset, args):
    columns = dataset.column_names or list(next(iter(dataset), {}))
    required = [args.input_column, args.answer_column]
    if args.labels:
        required.append(args.label_column)
    if args.sources:
        required.append('source')
    if args.pretraining_labels:
        required.append('required_pretraining_labels')
    if any(c not in columns for c in required):
        raise ValueError(f'Missing required columns {required}; available: {columns}')
    wanted, sources, exposed = set(args.labels or []), set(args.sources or []), set(args.pretraining_labels or [])

    def keep(row):
        if wanted and row[args.label_column] not in wanted:
            return False
        if sources and row['source'] not in sources:
            return False
        if exposed:
            needed = row['required_pretraining_labels']
            if not isinstance(needed, list) or not needed or not all(isinstance(v, str) for v in needed) or not set(needed) <= LABELS:
                raise ValueError('required_pretraining_labels must be a nonempty list of known labels.')
            if not set(needed) <= exposed:
                return False
        for column in [args.input_column, args.answer_column]:
            value = row[column]
            if value is None:
                return False
            if not isinstance(value, str):
                raise ValueError(f'{column} must contain strings.')
            if not value.strip():
                return False
        return True
    return dataset.filter(keep)


def encode_example(question, answer, tokenizer, args):
    if args.prompt_format == 'chat':
        messages = ([{'role': 'system', 'content': args.system_prompt}] if args.system_prompt else [])
        messages += [{'role': 'user', 'content': question}]
        prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(messages + [{'role': 'assistant', 'content': answer}],
                                             tokenize=True, add_generation_prompt=False)
        if full[:len(prefix)] != prefix:
            raise ValueError('Chat template has an unstable generation prefix. Use --prompt_format plain or a compatible template.')
    else:
        text = (args.system_prompt + '\n\n' if args.system_prompt else '') + f'Question: {question}\nAnswer:'
        prefix = ([tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else [])
        prefix += tokenizer(text, add_special_tokens=False)['input_ids']
        # Independent completion encoding matches generation from this prefix,
        # without delimiter searches or ambiguous joint BPE mask boundaries.
        completion = tokenizer(' ' + answer, add_special_tokens=False)['input_ids']
        if not completion or completion[-1] != tokenizer.eos_token_id:
            completion += [tokenizer.eos_token_id]
        full = prefix + completion
    if len(full) > args.max_seq_length:
        return None  # Keep complete pairs; never silently truncate the answer.
    labels = [-100] * len(prefix) + full[len(prefix):]
    if not prefix or len(full) <= len(prefix) or all(v == -100 for v in labels[1:]):
        raise ValueError('No causal answer targets after formatting.')
    return {'input_ids': full, 'attention_mask': [1] * len(full), 'labels': labels}


def tokenize_qa(dataset, tokenizer, args):
    columns = dataset.column_names or list(next(iter(dataset)))

    def tokenize(batch):
        output = {'input_ids': [], 'attention_mask': [], 'labels': []}
        for question, answer in zip(batch[args.input_column], batch[args.answer_column]):
            row = encode_example(question, answer, tokenizer, args)
            if row is not None:
                for key in output:
                    output[key].append(row[key])
        return output
    features = Features({k: Sequence(Value('int64')) for k in ['input_ids', 'attention_mask', 'labels']})
    kwargs = dict(batched=True, batch_size=args.preprocessing_batch_size, remove_columns=columns, features=features)
    if not args.streaming:
        kwargs.update(num_proc=args.preprocessing_num_workers, load_from_cache_file=not args.overwrite_cache,
                      desc='Formatting QA; dropping overlength pairs')
    return dataset.map(tokenize, **kwargs)


class AnswerCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        inputs = [{k: row[k] for k in ['input_ids', 'attention_mask']} for row in features]
        batch = self.tokenizer.pad(inputs, padding=True, return_tensors='pt')
        length = batch['input_ids'].shape[1]
        batch['labels'] = torch.tensor([list(row['labels']) + [-100] * (length-len(row['labels'])) for row in features])
        return batch


def build_model(args, data, training, tokenizer, config):
    shared = dict(revision=args.model_revision, trust_remote_code=args.trust_remote_code, cache_dir=data.cache_dir)
    kwargs = {'torch_dtype': 'auto' if args.model_dtype == 'auto' else getattr(torch, args.model_dtype)}
    if args.attn_implementation:
        kwargs['attn_implementation'] = args.attn_implementation
    quantized = args.load_in_4bit or args.load_in_8bit
    if quantized:
        from transformers import BitsAndBytesConfig
        compute = torch.bfloat16 if training.bf16 else torch.float16 if training.fp16 else torch.float32
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=args.load_in_4bit,
            load_in_8bit=args.load_in_8bit, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute), device_map={'': training.local_process_index})
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, config=config, **shared, **kwargs)
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    if training.gradient_checkpointing:
        model.config.use_cache = False
    if args.use_lora:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        if quantized:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=training.gradient_checkpointing)
        elif training.gradient_checkpointing:
            model.enable_input_require_grads()
        targets = args.lora_target_modules
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=args.lora_r,
            lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            target_modules='all-linear' if targets == ['all-linear'] else targets, bias='none'))
        model.print_trainable_parameters()
    return model


def check_resume(resume, output, model_args, data_args, training_args):
    if not resume:
        return
    source = Path(resume).parent / 'sft_config.json'
    if not source.exists():
        source = output / 'sft_config.json'
    if not source.exists():
        raise ValueError('Resume requires sft_config.json from this script. Start a new SFT run using --model_name_or_path for a pretraining checkpoint.')
    old = json.loads(source.read_text())
    ignored = {'cache_dir', 'preprocessing_num_workers', 'preprocessing_batch_size', 'overwrite_cache'}
    current = {k: v for k, v in asdict(data_args).items() if k not in ignored}
    previous_data = {**asdict(DataArguments()), **old['data']}
    previous = {k: v for k, v in previous_data.items() if k not in ignored}
    if old['model'] != asdict(model_args) or current != previous or old['training']['seed'] != training_args.seed:
        raise ValueError('Resume model/data/seed differs from the saved run; choose a new output directory.')


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    parser.set_defaults(report_to='none')
    if len(sys.argv) == 2 and sys.argv[1].endswith('.json'):
        values = json.loads(Path(sys.argv[1]).read_text()); values.setdefault('report_to', 'none')
        model_args, data_args, training_args = parser.parse_dict(values)
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    validate_args(model_args, data_args, training_args)
    set_seed(training_args.seed)
    output = Path(training_args.output_dir)
    resume = training_args.resume_from_checkpoint
    if resume is True:
        resume = get_last_checkpoint(str(output)) if output.exists() else None
        if not resume:
            raise ValueError('No checkpoint to resume.')
    if output.exists() and any(output.iterdir()) and not training_args.overwrite_output_dir and not resume:
        resume = get_last_checkpoint(str(output))
        if not resume:
            raise ValueError('Output directory is not empty; choose another directory or --overwrite_output_dir.')
    check_resume(resume, output, model_args, data_args, training_args)
    shared = dict(revision=model_args.model_revision, trust_remote_code=model_args.trust_remote_code, cache_dir=data_args.cache_dir)
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, **shared)
    if config.is_encoder_decoder:
        raise ValueError('This script requires a decoder-only causal LM.')
    tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name_or_path or model_args.model_name_or_path, **shared)
    if tokenizer.eos_token_id is None:
        raise ValueError('SFT requires a tokenizer with EOS.')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    if data_args.prompt_format == 'chat' and not tokenizer.chat_template:
        raise ValueError('No chat template; use --prompt_format plain for base models.')
    limits = [n for n in [tokenizer.model_max_length, getattr(config, 'max_position_embeddings', None),
                          getattr(config, 'n_positions', None)] if isinstance(n, int) and n < 10**9]
    if limits and data_args.max_seq_length > min(limits):
        raise ValueError(f'--max_seq_length exceeds context limit {min(limits)}.')
    stats = {}
    with training_args.main_process_first(desc='prepare QA data'):
        train, validation = load_qa(data_args)
        prepared = []
        for name, dataset, limit in [('train', train, data_args.max_train_samples), ('validation', validation, data_args.max_eval_samples)]:
            if dataset is None:
                prepared.append(None); continue
            dataset = filter_qa(dataset, data_args)
            if name == 'train' and data_args.streaming:
                dataset = dataset.shuffle(seed=training_args.seed, buffer_size=data_args.shuffle_buffer_size)
            dataset = limit_documents(dataset, limit, data_args.streaming)
            require_examples(dataset, name, data_args.streaming)
            before = None if data_args.streaming else len(dataset)
            dataset = tokenize_qa(dataset, tokenizer, data_args)
            require_examples(dataset, name, data_args.streaming)
            stats[name] = {'before_length_filter': before, 'usable': None if data_args.streaming else len(dataset)}
            logger.info('%s preprocessing: %s', name, stats[name])
            prepared.append(dataset)
        train, validation = prepared
    model = build_model(model_args, data_args, training_args, tokenizer, config)
    trainer = Trainer(model=model, args=training_args, train_dataset=train, eval_dataset=validation,
                      processing_class=tokenizer, data_collator=AnswerCollator(tokenizer))
    if trainer.is_world_process_zero():
        output.mkdir(parents=True, exist_ok=True)
        (output/'sft_config.json').write_text(json.dumps({'model': asdict(model_args), 'data': asdict(data_args),
            'training': training_args.to_dict(), 'preprocessing': stats, 'objective': 'answer_only_causal_loss',
            'overlength_policy': 'drop_entire_pair'}, indent=2)+'\n')
    result = trainer.train(resume_from_checkpoint=resume)
    trainer.save_model()
    trainer.log_metrics('train', result.metrics); trainer.save_metrics('train', result.metrics); trainer.save_state()
    if validation is not None:
        metrics = trainer.evaluate()
        trainer.log_metrics('eval', metrics); trainer.save_metrics('eval', metrics)


if __name__ == '__main__':
    main()
