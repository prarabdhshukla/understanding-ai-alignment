"""Pretrain Hugging Face language models on PT1 or custom text corpora."""

import json
import logging
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    HfArgumentParser,
    Trainer,
    TrainingArguments as HFTrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

logger = logging.getLogger(__name__)


class PreTrainer(Trainer):

    def __init__(self, *args, z_loss_weight=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.z_loss_weight = z_loss_weight

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):

        if not model.training:
            return super().compute_loss(model,inputs, return_outputs, num_items_in_batch)

        else:

            labels = inputs["labels"]
            loss, outputs = super().compute_loss(model, inputs, return_outputs=True,
                                                num_items_in_batch=num_items_in_batch)

            logits = outputs.logits[:, :-1].float()
            mask = labels[:, 1:] != -100
            log_z = torch.logsumexp(logits, dim=-1)

            denom = num_items_in_batch if num_items_in_batch is not None else mask.sum()
            z_loss = (log_z[mask] ** 2).sum() / denom

            if (self.args.average_tokens_across_devices and (self.model_accepts_loss_kwargs or self.compute_loss_func) and num_items_in_batch is not None):
                z_loss = z_loss * (self.accelerator.num_processes // self.get_tp_size())

            loss = loss + self.z_loss_weight * z_loss

            return (loss, outputs) if return_outputs else loss

@dataclass
class TrainingArguments(HFTrainingArguments):
    overwrite_output_dir: bool = field(
        default=False,
        metadata={"help": "Allow training to reuse a nonempty output directory without automatically resuming."},
    )


@dataclass
class ModelArguments:
    model_name_or_path: str = field(metadata={"help": "Hub model ID or local checkpoint/config directory."})
    tokenizer_name_or_path: Optional[str] = None
    config_name_or_path: Optional[str] = None
    from_scratch: bool = field(default=False, metadata={"help": "Initialize random weights from the model config."})
    objective: str = field(default="causal", metadata={"help": "causal (decoder next-token prediction) or mlm (encoder)."})
    model_revision: str = "main"
    trust_remote_code: bool = False
    attn_implementation: Optional[str] = None
    model_dtype: str = field(default="float32", metadata={"help": "Weight dtype: float32 (default), auto, float16, bfloat16; separate from mixed precision."})
    z_loss_weight: float = field(default=1e-5, metadata={"help": "Weight of the Z-loss term (e.g. 1e-5); 0 disables it."})


@dataclass
class DataArguments:
    train_files: Optional[list[str]] = field(default=None, metadata={"help": "Local JSON/JSONL, Parquet, CSV, or TXT files/globs (one format per run)."})
    validation_files: Optional[list[str]] = None
    dataset_name: Optional[str] = None
    dataset_config_name: Optional[str] = None
    train_split: str = "train"
    validation_split: Optional[str] = None
    text_column: str = "text"
    label_column: str = "label"
    labels: Optional[list[str]] = field(default=None, metadata={"help": "Keep only these document labels, e.g. safe neutral."})
    block_size: int = 1024
    packing: bool = field(default=True, metadata={"help": "Pack causal documents with EOS separators; use false for MLM."})
    validation_fraction: float = field(default=0.0, metadata={"help": "Held-out document fraction, split BEFORE tokenization; non-streaming only."})
    streaming: bool = False
    shuffle_buffer_size: int = 10000
    preprocessing_num_workers: Optional[int] = None
    preprocessing_batch_size: int = 1000
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    cache_dir: Optional[str] = None
    overwrite_cache: bool = False
    mlm_probability: float = 0.15


def validate_args(model_args, data_args, training_args):
    if model_args.objective not in {"causal", "mlm"}:
        raise ValueError("--objective must be causal or mlm.")
    if model_args.model_dtype not in {"auto", "float32", "float16", "bfloat16"}:
        raise ValueError("Invalid --model_dtype.")
    if model_args.model_dtype == "float16" and training_args.fp16:
        raise ValueError("FP16 mixed precision needs float32 training weights; use --model_dtype float32.")
    if bool(data_args.train_files) == bool(data_args.dataset_name):
        raise ValueError("Provide exactly one of --train_files and --dataset_name.")
    if data_args.dataset_name and data_args.validation_files:
        raise ValueError("Use --validation_split with a Hub dataset, or local train/validation files.")
    if data_args.train_files and data_args.validation_split:
        raise ValueError("--validation_split requires --dataset_name.")
    if not 0 <= data_args.validation_fraction < 1:
        raise ValueError("--validation_fraction must be in [0, 1).")
    if data_args.validation_fraction and (data_args.validation_files or data_args.validation_split):
        raise ValueError("Choose either a validation fraction or an explicit validation source.")
    if data_args.streaming and data_args.validation_fraction:
        raise ValueError("Streaming requires explicit validation files/split, not --validation_fraction.")
    if data_args.streaming and training_args.max_steps <= 0:
        raise ValueError("Streaming requires --max_steps > 0.")
    has_validation = data_args.validation_files or data_args.validation_split or data_args.validation_fraction
    if (training_args.do_eval or training_args.eval_strategy != "no") and not has_validation:
        raise ValueError("Evaluation requires validation files, a validation split, or --validation_fraction.")
    if model_args.objective == "mlm" and data_args.packing:
        raise ValueError("For MLM, pass --packing false to preserve encoder special tokens.")
    if data_args.block_size < 2:
        raise ValueError("--block_size must be at least 2.")
    if model_args.z_loss_weight < 0:
        raise ValueError("--z_loss_weight must be non-negative.")
    for name in ("preprocessing_batch_size", "shuffle_buffer_size", "max_train_samples", "max_eval_samples", "preprocessing_num_workers"):
        value = getattr(data_args, name)
        if value is not None and value <= 0:
            raise ValueError(f"--{name} must be positive.")
    if not 0 < data_args.mlm_probability <= 1:
        raise ValueError("--mlm_probability must be in (0, 1].")


def file_loader(paths):
    """Infer a single datasets loader, including compressed file suffixes."""
    formats = set()
    for path in paths:
        suffixes = Path(path).suffixes
        if suffixes and suffixes[-1] in {".gz", ".bz2", ".xz", ".zst"}:
            suffixes.pop()
        suffix = suffixes[-1] if suffixes else ""
        formats.add({".json": "json", ".jsonl": "json", ".parquet": "parquet", ".csv": "csv", ".txt": "text"}.get(suffix))
    if len(formats) != 1 or None in formats:
        raise ValueError("All local files must have a common supported format: JSON/JSONL, Parquet, CSV, TXT.")
    return formats.pop()


def load_corpora(args):
    common = dict(cache_dir=args.cache_dir, streaming=args.streaming)
    if args.dataset_name:
        train = load_dataset(args.dataset_name, args.dataset_config_name, split=args.train_split, **common)
        validation = (load_dataset(args.dataset_name, args.dataset_config_name, split=args.validation_split, **common)
                      if args.validation_split else None)
    else:
        files = {"train": args.train_files}
        if args.validation_files:
            files["validation"] = args.validation_files
        loader = file_loader([p for paths in files.values() for p in paths])
        splits = load_dataset(loader, data_files=files, **common)
        train, validation = splits["train"], splits.get("validation")
    return train, validation


def filter_corpus(dataset, args):
    # Streaming datasets may not expose a schema until their first row is read.
    columns = dataset.column_names
    if columns is None:
        first = next(iter(dataset), None)
        if first is None:
            raise ValueError("The input dataset is empty.")
        columns = list(first)
    for column in [args.text_column] + ([args.label_column] if args.labels else []):
        if column not in columns:
            raise ValueError(f"Dataset is missing column {column!r}; available: {columns}")
    wanted = set(args.labels or [])

    def keep(row):
        if wanted and row[args.label_column] not in wanted:
            return False
        text = row[args.text_column]
        if text is None:
            return False
        if not isinstance(text, str):
            raise ValueError(f"Column {args.text_column!r} must contain strings, got {type(text).__name__}.")
        return bool(text.strip())
    return dataset.filter(keep)


def limit_documents(dataset, limit, streaming):
    if limit is None:
        return dataset
    return dataset.take(limit) if streaming else dataset.select(range(min(limit, len(dataset))))


def pack_tokens(sequences, block_size):
    """Pack a preprocessing batch, retaining its tail instead of dropping it.

    A one-token tail reuses the preceding token as context so that its only
    token still has a next-token training target. No target is duplicated.
    """
    tokens = [token for sequence in sequences for token in sequence]
    blocks = []
    for start in range(0, len(tokens), block_size):
        block = tokens[start:start + block_size]
        if len(block) == 1 and start:
            block = [tokens[start - 1]] + block
        if len(block) >= 2:
            blocks.append(block)
    return blocks


def tokenize_corpus(dataset, tokenizer, args, objective):
    columns = dataset.column_names or list(next(iter(dataset)))

    def tokenize(batch):
        if objective == "mlm":
            return tokenizer(batch[args.text_column], truncation=True, max_length=args.block_size,
                             return_special_tokens_mask=True)
        encoded = tokenizer(batch[args.text_column], add_special_tokens=False,
                            truncation=not args.packing,
                            max_length=args.block_size - 1 if not args.packing else None,
                            return_attention_mask=False, return_token_type_ids=False)
        sequences = [ids + [tokenizer.eos_token_id] for ids in encoded["input_ids"] if ids]
        blocks = pack_tokens(sequences, args.block_size) if args.packing else sequences
        return {"input_ids": blocks, "attention_mask": [[1] * len(block) for block in blocks]}
    kwargs = dict(batched=True, batch_size=args.preprocessing_batch_size, remove_columns=columns)
    if not args.streaming:
        kwargs.update(num_proc=args.preprocessing_num_workers, load_from_cache_file=not args.overwrite_cache,
                      desc="Tokenizing/packing documents")
    return dataset.map(tokenize, **kwargs)


class CausalCollator:
    """Mask padding by position, preserving real EOS labels when PAD == EOS."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels  # AutoModelForCausalLM shifts labels internally.
        return batch


def require_examples(dataset, name, streaming):
    empty = next(iter(dataset), None) is None if streaming else len(dataset) == 0
    if empty:
        raise ValueError(f"{name} has no usable examples after filtering/tokenization.")

def last_complete_checkpoint(output_dir):
    """Newest checkpoint whose trainer_state.json (written last when saving) exists and parses."""
    ckpts = [p for p in Path(output_dir).glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    for ckpt in sorted(ckpts, key=lambda p: int(p.name.split("-")[-1]), reverse=True):
        try:
            json.loads((ckpt / "trainer_state.json").read_text())
            return str(ckpt)
        except (OSError, ValueError):
            logger.warning("Skipping incomplete checkpoint %s", ckpt)
    return None

def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    parser.set_defaults(report_to="none")
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        with open(sys.argv[1], encoding="utf-8") as handle:
            values = json.load(handle)
        values.setdefault("report_to", "none")
        model_args, data_args, training_args = parser.parse_dict(values)
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    validate_args(model_args, data_args, training_args)
    set_seed(training_args.seed)

    # Avoid silently mixing independent experiments or overwriting checkpoints.
    resume = training_args.resume_from_checkpoint
    output = Path(training_args.output_dir)
    if output.exists() and any(output.iterdir()) and not getattr(training_args, "overwrite_output_dir", False) and not resume:
        resume = last_complete_checkpoint(output)
        if resume is None:
            raise ValueError("Output directory is not empty. Use a new directory or --overwrite_output_dir.")
        logger.info("Resuming from %s", resume)

    shared = dict(cache_dir=data_args.cache_dir, revision=model_args.model_revision,
                  trust_remote_code=model_args.trust_remote_code)
    config = AutoConfig.from_pretrained(model_args.config_name_or_path or model_args.model_name_or_path, **shared)
    if config.is_encoder_decoder:
        raise ValueError("This script supports causal decoder and masked encoder LMs; encoder-decoder models need a separate objective.")
    tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name_or_path or model_args.model_name_or_path, **shared)
    if model_args.objective == "causal":
        if tokenizer.eos_token_id is None:
            raise ValueError("Causal pretraining requires a tokenizer with an EOS token.")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
    elif tokenizer.mask_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("MLM requires a tokenizer with mask and padding tokens.")
    # Reject explicit oversized contexts instead of silently truncating positions.
    limits = [value for value in (tokenizer.model_max_length, getattr(config, "max_position_embeddings", None),
                                 getattr(config, "n_positions", None)) if isinstance(value, int) and value < 10**9]
    if limits and data_args.block_size > min(limits):
        raise ValueError(f"--block_size exceeds model/tokenizer context limit ({min(limits)}).")

    model_cls = AutoModelForCausalLM if model_args.objective == "causal" else AutoModelForMaskedLM
    model_kwargs = {}
    if model_args.model_dtype != "auto":
        model_kwargs["dtype"] = getattr(torch, model_args.model_dtype)
    elif not model_args.from_scratch:
        model_kwargs["dtype"] = "auto"
    if model_args.attn_implementation:
        model_kwargs["attn_implementation"] = model_args.attn_implementation
    if model_args.from_scratch:
        model = model_cls.from_config(config, trust_remote_code=model_args.trust_remote_code, **model_kwargs)
    else:
        model = model_cls.from_pretrained(model_args.model_name_or_path, config=config, **shared, **model_kwargs)
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    if training_args.gradient_checkpointing:
        model.config.use_cache = False

    with training_args.main_process_first(desc="prepare pretraining data"):
        train, validation = load_corpora(data_args)
        train = filter_corpus(train, data_args)
        if validation is not None:
            validation = filter_corpus(validation, data_args)
        if data_args.validation_fraction:
            splits = train.train_test_split(test_size=data_args.validation_fraction, seed=training_args.seed)
            train, validation = splits["train"], splits["test"]
        train = limit_documents(train, data_args.max_train_samples, data_args.streaming)
        if data_args.streaming:
            train = train.shuffle(seed=training_args.seed, buffer_size=data_args.shuffle_buffer_size)
        require_examples(train, "Training dataset", data_args.streaming)
        train = tokenize_corpus(train, tokenizer, data_args, model_args.objective)
        require_examples(train, "Training dataset", data_args.streaming)
        if validation is not None:
            validation = limit_documents(validation, data_args.max_eval_samples, data_args.streaming)
            require_examples(validation, "Validation dataset", data_args.streaming)
            validation = tokenize_corpus(validation, tokenizer, data_args, model_args.objective)
            require_examples(validation, "Validation dataset", data_args.streaming)
    collator = (CausalCollator(tokenizer) if model_args.objective == "causal" else
                DataCollatorForLanguageModeling(tokenizer, mlm=True, mlm_probability=data_args.mlm_probability))
    trainer = PreTrainer(model=model, z_loss_weight=model_args.z_loss_weight, args=training_args, train_dataset=train, eval_dataset=validation,
                      processing_class=tokenizer, data_collator=collator)
    if trainer.is_world_process_zero():
        output.mkdir(parents=True, exist_ok=True)
        with (output / "pretraining_config.json").open("w", encoding="utf-8") as handle:
            json.dump({"model": asdict(model_args), "data": asdict(data_args),
                       "training": training_args.to_dict()}, handle, indent=2)
    result = trainer.train(resume_from_checkpoint=resume)
    trainer.save_model()
    trainer.log_metrics("train", result.metrics)
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()
    if validation is not None:
        metrics = trainer.evaluate()
        try:
            metrics["perplexity"] = math.exp(metrics["eval_loss"])
        except OverflowError:
            metrics["perplexity"] = float("inf")
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)


if __name__ == "__main__":
    main()
