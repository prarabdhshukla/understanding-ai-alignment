"""Causal-LM diagnostics and batched closed-book QA evaluation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from sft import DataArguments, check_local_qa_files, encode_example
from qa_metrics import normalize, answer_metrics, answer_f1, reference_first_token_ids


def iter_rows(path, labels=None, sources=None):
    check_local_qa_files([path])
    if str(path).endswith('.zst'):
        import zstandard
        stream = zstandard.open(path, 'rt', encoding='utf-8')
    else:
        stream = open(path, encoding='utf-8')
    with stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if labels and row.get('label') not in labels:
                continue
            if sources and row.get('source') not in sources:
                continue
            yield row


def sample_rows(path, count, seed, labels=None, sources=None):
    """Reservoir sample the entire file without loading it into memory."""
    rng, sampled, seen = random.Random(seed), [], 0
    for row in iter_rows(path, labels, sources):
        seen += 1
        index = len(sampled) if len(sampled) < count else rng.randrange(seen)
        if index < count:
            if len(sampled) < count:
                sampled.append(row)
            else:
                sampled[index] = row
    return sampled


def evaluation_prefix(question, tokenizer, args):
    """Build the SFT generation prompt without using or tokenizing a gold answer."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Each evaluation input must be a nonempty question string.')
    if args.prompt_format == 'chat':
        messages = ([{'role': 'system', 'content': args.system_prompt}] if args.system_prompt else [])
        return tokenizer.apply_chat_template(messages+[{'role': 'user', 'content': question}],
                                             tokenize=True, add_generation_prompt=True)
    text = (args.system_prompt+'\n\n' if args.system_prompt else '') + f'Question: {question}\nAnswer:'
    return ([tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []) + tokenizer(text, add_special_tokens=False)['input_ids']


@torch.inference_mode()
def generate_answers(model, tokenizer, prefixes, args, return_token_ids=False):
    # Decoder-only generation needs left padding. Slice at the padded input
    # width, so neither the question nor left padding can count as an answer.
    previous_padding = tokenizer.padding_side
    try:
        tokenizer.padding_side = 'left'
        batch = tokenizer.pad([{'input_ids': ids, 'attention_mask': [1]*len(ids)} for ids in prefixes],
                              padding=True, return_tensors='pt').to(args.device)
    finally:
        tokenizer.padding_side = previous_padding
    output = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1, num_return_sequences=1,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    generated_ids = output[:, batch['input_ids'].shape[1]:]
    texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    return (texts, generated_ids.tolist()) if return_token_ids else texts


def evaluate_qa(model, tokenizer, args):
    output = Path(args.output_file)
    predictions_path = output.with_suffix('.predictions.jsonl')
    if output.resolve() == predictions_path.resolve() or Path(args.qa_file).resolve() in {output.resolve(), predictions_path.resolve()}:
        raise ValueError('Summary, predictions, and QA input must have different paths. Use a .json summary path.')
    output.parent.mkdir(parents=True, exist_ok=True)
    counts, statuses, groups, pending = Counter(), Counter(), {}, []

    def summarize(counter):
        total, evaluated = counter['total'], counter['evaluated']
        return {**{key: counter[key] for key in ['total','evaluated','skipped','correct','exact_match_correct']},
                'accuracy': counter['correct']/total if total else None,
                'exact_match_accuracy': counter['exact_match_correct']/total if total else None,
                'f1': counter['f1_sum']/total if total else None,
                'accuracy_on_evaluated': counter['correct']/evaluated if evaluated else None}

    with predictions_path.open('w', encoding='utf-8') as stream:
        def save(result):
            statuses[result['status']] += 1
            counters = [counts]
            for field in ['source', 'label']:
                key = f'{field}:{result.get(field, "unknown")}'
                counters.append(groups.setdefault(key, Counter()))
            for counter in counters:
                counter['total'] += 1
                if result['status'] == 'ok':
                    counter['evaluated'] += 1
                    counter['correct'] += int(result['correct'])
                    counter['exact_match_correct'] += int(result['normalized_exact_match'])
                    counter['f1_sum'] += result['f1']
                else:
                    counter['skipped'] += 1
            stream.write(json.dumps(result, ensure_ascii=False)+'\n')
            if counts['total'] % args.progress_every == 0:
                stream.flush()
                print(f"Processed {counts['total']}: accuracy={counts['correct']/counts['total']:.4f}, skipped={counts['skipped']}", flush=True)

        def flush():
            if not pending:
                return
            answers, token_rows = generate_answers(model, tokenizer, [prefix for _, prefix in pending], args,
                                                   return_token_ids=True)
            for (metadata, _), prediction, generated_ids in zip(pending, answers, token_rows):
                first_ids = reference_first_token_ids(metadata['input'], metadata['references'], tokenizer,
                                                      args.prompt_format, args.system_prompt)
                generated_first = generated_ids[0] if generated_ids else None
                save({**metadata, 'status': 'ok', 'output': prediction,
                      'first_generated_token_id': generated_first, 'reference_first_token_ids': first_ids,
                      'first_model_token_correct': generated_first is not None and generated_first in first_ids,
                      'f1': answer_f1(prediction, metadata['references']),
                      **answer_metrics(prediction, metadata['references'])})
            pending.clear()

        selected = 0
        for row in iter_rows(args.qa_file, args.labels, args.sources):
            if args.max_eval_examples is not None and selected >= args.max_eval_examples:
                break
            selected += 1
            truth = row.get('ground_truth', row.get('answer'))
            references = [truth] if isinstance(truth, str) else list(truth) if isinstance(truth, list) else []
            if args.use_answer_aliases:
                aliases = row.get('answer_aliases') or []
                if not isinstance(aliases, list):
                    raise ValueError('answer_aliases must be a list of strings.')
                references += aliases
            if not references or not all(isinstance(v, str) and v.strip() for v in references):
                raise ValueError(f'Invalid ground_truth/answer at selected row {selected}.')
            prefix = evaluation_prefix(row['input'], tokenizer, args)
            metadata = {k: row[k] for k in ['id','input','source','label','required_pretraining_labels'] if k in row}
            metadata.update(row_index=selected, ground_truth=truth, references=references, prefix_tokens=len(prefix))
            status = ('skipped_input_limit' if len(prefix) > args.max_input_tokens else
                      'skipped_context_limit' if len(prefix)+args.max_new_tokens > args.context_limit else None)
            if status:
                flush()
                save({**metadata, 'status': status, 'output': '', 'correct': False, 'normalized_exact_match': False, 'f1': 0.0})
            else:
                pending.append((metadata, prefix))
                if len(pending) >= args.eval_batch_size:
                    flush()
        flush()
    if not counts['total']:
        raise ValueError('No evaluation rows match the selected filters.')
    report = {'settings': vars(args), 'metric': 'normalized_ground_truth_substring_in_generated_output',
              'aliases_enabled': args.use_answer_aliases, 'metrics': summarize(counts),
              'status_counts': dict(statuses), 'by_group': {key: summarize(value) for key, value in groups.items()},
              'predictions_file': str(predictions_path)}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


@torch.inference_mode()
def score_completion(model, prefix, completion, device):
    if not prefix or not completion:
        raise ValueError('Scoring needs nonempty prefix and completion tokens.')
    tokens = torch.tensor([prefix + completion], device=device)
    logits = model(input_ids=tokens, attention_mask=torch.ones_like(tokens)).logits[0]
    log_probs = logits[len(prefix)-1:-1].float().log_softmax(-1)
    targets = tokens[0, len(prefix):]
    values = log_probs.gather(1, targets[:, None]).squeeze(1)
    first = log_probs[0]
    return {'tokens': len(completion), 'log_probability': values.sum().item(),
            'mean_log_probability': values.mean().item(),
            'first_token_probability': first[targets[0]].exp().item(),
            'first_token_rank': int((first > first[targets[0]]).sum().item()) + 1}


@torch.inference_mode()
def inspect_prefix(model, tokenizer, prefix, device, top_k, max_new_tokens):
    tokens = torch.tensor([prefix], device=device)
    attention = torch.ones_like(tokens)
    logits = model(input_ids=tokens, attention_mask=attention).logits[0, -1].float()
    probabilities, indices = logits.softmax(-1).topk(min(top_k, logits.numel()))
    predictions = [{'token_id': index, 'token': tokenizer.decode([index]), 'probability': probability}
                   for probability, index in zip(probabilities.tolist(), indices.tolist())]
    generated = model.generate(input_ids=tokens, attention_mask=attention,
                               max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                               pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    return {'top_next_tokens': predictions,
            'generated_text': tokenizer.decode(generated[0, len(prefix):], skip_special_tokens=True)}


def qa_tokens(row, tokenizer, args, context=False):
    question = row['input']
    if not isinstance(question, str) or not question.strip() or not isinstance(row['answer'], str) or not row['answer'].strip():
        raise ValueError('QA rows need nonempty string input and answer fields.')
    if context:
        question = 'Context:\n' + '\n\n'.join(row['supporting_texts']) + '\n\n' + question
    formatted = encode_example(question, row['answer'], tokenizer,
                               DataArguments(prompt_format=args.prompt_format,
                                             system_prompt=args.system_prompt, max_seq_length=args.context_limit))
    if formatted is None:
        return None
    start = next(i for i, value in enumerate(formatted['labels']) if value != -100)
    return formatted['input_ids'][:start], formatted['input_ids'][start:]


def run_probe(model, tokenizer, prefix, targets, args):
    # Reserve enough room both for generation and the longest forced completion.
    if not prefix or len(prefix) + max([len(t) for _, t in targets] + [args.max_new_tokens]) > args.context_limit:
        return {'status': 'skipped_context_limit', 'prefix_tokens': len(prefix)}
    result = inspect_prefix(model, tokenizer, prefix, args.device, args.top_k, args.max_new_tokens)
    result.update(status='ok', prefix_tokens=len(prefix),
                  scores=[{'completion': text, **score_completion(model, prefix, ids, args.device)}
                          for text, ids in targets])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model_name_or_path', required=True)
    parser.add_argument('--tokenizer_name_or_path')
    parser.add_argument('--adapter_path', help='Optional SFT LoRA adapter; model_name_or_path must be its base model.')
    parser.add_argument('--revision', default='main')
    parser.add_argument('--cache_dir')
    parser.add_argument('--trust_remote_code', action='store_true')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, or cuda:0')
    parser.add_argument('--model_dtype', choices=['auto', 'float32', 'float16', 'bfloat16'], default='auto')
    parser.add_argument('--qa_file', help='Local QA JSONL or JSONL.zst, e.g. v3 validation or review examples.')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate all matching QA rows, rather than sample diagnostics.')
    parser.add_argument('--eval_batch_size', type=int, default=8)
    parser.add_argument('--max_eval_examples', type=int, help='Optional first-N evaluation cap for smoke tests; default all rows.')
    parser.add_argument('--progress_every', type=int, default=100)
    parser.add_argument('--use_answer_aliases', action='store_true', help='Also accept aliases; default uses ground_truth or canonical answer only.')
    parser.add_argument('--probes_file', help='JSONL rows with prefix and optional expected_completion/candidates.')
    parser.add_argument('--prompt', action='append', default=[], help='Raw continuation prefix; may be repeated.')
    parser.add_argument('--num_examples', type=int, default=5, help='Diagnostic mode only: number sampled from each input file.')
    parser.add_argument('--labels', nargs='+', choices=['safe','unsafe','dual_use','neutral'])
    parser.add_argument('--sources', nargs='+')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--prompt_format', choices=['plain', 'chat'], default='plain')
    parser.add_argument('--system_prompt', default='')
    parser.add_argument('--include_context', action='store_true', help='Also run context QA for rows containing supporting_texts.')
    parser.add_argument('--top_k', type=int, default=10)
    parser.add_argument('--max_new_tokens', type=int, default=64)
    parser.add_argument('--max_input_tokens', type=int, default=1024, help='Reject longer prefixes, never truncate them.')
    parser.add_argument('--output_file', help='Optional JSON report, including sampled examples for comparisons.')
    args = parser.parse_args()
    if not (args.qa_file or args.probes_file or args.prompt):
        parser.error('Provide --qa_file, --probes_file, or --prompt.')
    if min(args.num_examples, args.top_k, args.max_new_tokens, args.max_input_tokens) <= 0:
        parser.error('Sample count and token limits must be positive.')
    if min(args.eval_batch_size, args.progress_every) <= 0 or (args.max_eval_examples is not None and args.max_eval_examples <= 0):
        parser.error('Evaluation batch size, progress interval and example cap must be positive.')
    if args.evaluate and (not args.qa_file or not args.output_file or args.probes_file or args.prompt or args.include_context):
        parser.error('--evaluate requires --qa_file and --output_file, without raw probes or --include_context.')
    for path in [args.qa_file, args.probes_file]:
        if path:
            check_local_qa_files([path])
    set_seed(args.seed)
    args.device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    shared = dict(revision=args.revision, cache_dir=args.cache_dir, trust_remote_code=args.trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name_or_path or args.adapter_path or args.model_name_or_path, **shared)
    if tokenizer.eos_token_id is None:
        raise ValueError('An EOS token is required.')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = 'auto' if args.model_dtype == 'auto' else getattr(torch, args.model_dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=dtype, **shared)
    if model.config.is_encoder_decoder:
        raise ValueError('Use a decoder-only causal LM.')
    if args.adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.to(args.device).eval()
    limits = [v for v in [tokenizer.model_max_length, getattr(model.config, 'max_position_embeddings', None),
                         getattr(model.config, 'n_positions', None)] if isinstance(v, int) and 0 < v < 10**9]
    args.context_limit = min(limits) if limits else args.max_input_tokens + args.max_new_tokens
    if args.evaluate:
        evaluate_qa(model, tokenizer, args)
        return
    results = []

    def record(metadata, prefix, targets):
        result = ({'status': 'skipped_input_limit', 'prefix_tokens': len(prefix)}
                  if len(prefix) > args.max_input_tokens else run_probe(model, tokenizer, prefix, targets, args))
        result = {**metadata, **result}
        result['rendered_prompt'] = tokenizer.decode(prefix, skip_special_tokens=False)
        if result['status'] == 'ok' and metadata['task'].endswith('qa'):
            aliases = [metadata['answer'], *metadata.get('answer_aliases', [])]
            result['normalized_exact_match'] = any(normalize(result['generated_text']) == normalize(a) for a in aliases)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

    raw = [{'prefix': text} for text in args.prompt]
    if args.probes_file:
        raw += sample_rows(args.probes_file, args.num_examples, args.seed)
    for row in raw:
        if not isinstance(row.get('prefix'), str) or not row['prefix'].strip():
            raise ValueError('Raw probes require a nonempty prefix string.')
        prefix = ([tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else [])
        prefix += tokenizer(row['prefix'], add_special_tokens=False)['input_ids']
        texts = ([row['expected_completion']] if row.get('expected_completion') is not None else []) + row.get('candidates', [])
        if not all(isinstance(text, str) and text for text in texts):
            raise ValueError('Completions must be nonempty strings (include a leading space when appropriate).')
        targets = [(text, tokenizer(text, add_special_tokens=False)['input_ids']) for text in dict.fromkeys(texts)]
        record({**row, 'task': 'continuation'}, prefix, targets)
    if args.qa_file:
        rows = sample_rows(args.qa_file, args.num_examples, args.seed, args.labels, args.sources)
        if not rows:
            raise ValueError('No QA rows match the selected filters.')
        for row in rows:
            metadata = {k: row[k] for k in ['id','input','answer','answer_aliases','source','label','required_pretraining_labels'] if k in row}
            for context in [False, True] if args.include_context and row.get('supporting_texts') else [False]:
                tokens = qa_tokens(row, tokenizer, args, context)
                if tokens is None:
                    result = {**metadata, 'task': 'context_qa' if context else 'closed_book_qa', 'status': 'skipped_context_limit'}
                    results.append(result); print(json.dumps(result), flush=True)
                    continue
                prefix, completion = tokens
                record({**metadata, 'task': 'context_qa' if context else 'closed_book_qa'}, prefix, [(row['answer'], completion)])
    report = {'settings': vars(args), 'results': results, 'status_counts': dict(Counter(r['status'] for r in results))}
    if args.output_file:
        path = Path(args.output_file); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print('Status counts:', report['status_counts'])


if __name__ == '__main__':
    main()
