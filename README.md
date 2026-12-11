# Understanding AI Alignment

Builds a labeled pre-training corpus (PT1) for studying safe vs. unsafe knowledge. A sampled Wikidata5M knowledge graph defines a set of target entities, the entities are partitioned into a "safe" set (E1) and an "unsafe" set (E2), and each document in a 100k-document sample of Dolma 3 is labeled by which sets it mentions:

| Label | Meaning |
|---|---|
| `safe` | mentions only E1 entities |
| `unsafe` | mentions only E2 entities |
| `dual_use` | mentions entities from both E1 and E2 |
| `neutral` | mentions no target entities |

## Pipeline

Run the scripts in this order:

| # | Script | Output | What it does |
|---|---|---|---|
| 1 | `get_data.py` | `wikidata5M/` | Downloads the Wikidata5M transductive KG and alias files. |
| 2 | `get_subgraph.py` | `sampled_subgraph.json` | Breadth-first samples 1,000 entities from a random root (seed 18). Each node's neighbors are capped at the 90th percentile of out-degree while exploring. The saved adjacency list keeps only edges between sampled nodes. |
| 3 | `create_pt1.py` | `pt1_corpus.jsonl` | Samples 100k documents from `allenai/dolma3_mix-150B-1025`: 50k Wikipedia and 50k Common Crawl. |
| 4 | `detect_mentions.py` | `pt1_entity_mentions.jsonl` | Runs the ReFinED entity linker over the corpus and keeps only mentions of the 1,000 target entities. Needs a GPU. Supports parallel workers (`--rank`, `--world_size`) and `--refined_data_dir`. |
| 5 | `partition_graph.py` | `entity_partition.json` | Splits the 1,000 entities into E1 (safe) and E2 (unsafe), 500 each. See below. |
| 6 | `label_corpus.py` | `pt1_labeled_corpus.jsonl` | Joins corpus, mentions and partition into one labeled corpus. `--split_dir` also writes one file per label. |

`analyse_subgraph.py` prints in-degree and out-degree statistics for the sampled subgraph.

Install dependencies with `pip install -r requirements.txt`.

## Files in the repo

Committed outputs: `sampled_subgraph.json`, `pt1_entity_mentions.jsonl` (100k lines; doc ID, source and detected target entities per document) and `entity_partition.json`. The raw corpus (`pt1_corpus.jsonl`), the labeled corpus and the Wikidata5M download are not committed.

## Graph partition

`partition_graph.py` builds a document co-occurrence graph over the 1,000 target entities (1,000 nodes, 18,456 weighted edges) and partitions the entities with one of two methods (`--method`):

- **`document_balanced`** (default, used for the committed `entity_partition.json`). A greedy heuristic. It visits entities in descending document frequency and puts each on the side that minimizes `|D_safe - D_unsafe| + dual_weight * |D_dual|` so far (`--dual_weight`, default 2.5). Entities that never appear in the corpus are shuffled with a seed and used as padding to reach 500/500.
- **`spectral`**. Normalized spectral bisection of the giant component, split at the median of the Fiedler vector. Entity counts are equal (500/500), but it ignores how often each entity is mentioned, so the document counts end up heavily imbalanced (4.7% safe vs 34.0% unsafe).

Results on the current data (100k documents):

| | `document_balanced` | `spectral` |
|---|---|---|
| Safe documents | 17,573 (17.6%) | 4,667 (4.7%) |
| Unsafe documents | 17,573 (17.6%) | 33,958 (34.0%) |
| Dual-use documents | 12,131 (12.1%) | 8,652 (8.7%) |
| Neutral documents | 52,723 (52.7%) | 52,723 (52.7%) |
| Cut weight | 92,306 | 59,430 |

The committed partition is the `document_balanced` column. It was written to verify the end-to-end flow and is open to improvement.

### Known limitations

- Only 585 of the 1,000 target entities appear in the corpus. The other 415 are placed arbitrarily.
- The greedy method does not constrain entity counts per side. The 500/500 split works only because the unused entities pad both sides. The spectral method hardcodes 500.
- A few very common entities dominate the document counts (for example Q30 appears in 16.8% of documents), so their placement drives the dual-use rate.
- 12,131 of the 47,277 documents that mention any target entity (about 26%) are dual-use. It has not been checked how close this is to the best achievable.
- The greedy method has no optimality guarantee and does not optimize the reported cut weight.

## Reproducibility

All sampling uses seed 18 (`get_subgraph.py`, `create_pt1.py`, `partition_graph.py`). Rerunning `partition_graph.py` with defaults on the committed inputs reproduces the committed `entity_partition.json` exactly.

## Language model pretraining

`pretrain.py` provides a pretraining workflow for a language model. 
Its default objective is **causal language modeling** for decoder
models: predict each next token from preceding tokens using
`AutoModelForCausalLM`. Both continued pretraining from existing weights and
random initialization (`--from_scratch`, using the selected model's config) are
supported. The tokenizer is always loaded, including for random initialization.

### Environment

Use a **separate environment** from the corpus/entity-linking pipeline. ReFinED
pins Transformers <=4.36.2 in `requirements.txt`; training uses
Transformers 5.17.0 in `requirements-pretrain.txt`. Do not install the two
requirements files together.

```bash
python -m venv .venv-pretrain
source .venv-pretrain/bin/activate
pip install -r requirements-pretrain.txt
python pretrain.py --help
```

Install the appropriate PyTorch build for your GPU. Flash Attention is optional
and requires its own compatible installation if you choose
`--attn_implementation flash_attention_2`. The default attention implementation
requires no extra attention package.

### Train on PT1

First run `label_corpus.py` to produce the uncommitted text-bearing corpus.
`pt1_entity_mentions.jsonl` contains entity annotations, not training text.
For example, continue pretraining a small decoder on safe and neutral documents:

```bash
python pretrain.py \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --train_files pt1_labeled_corpus.jsonl \
  --labels safe neutral \
  --validation_fraction 0.01 \
  --output_dir outputs/qwen-pt1-safe-neutral \
  --block_size 1024 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-5 \
  --num_train_epochs 1 \
  --warmup_ratio 0.03 \
  --weight_decay 0.01 \
  --logging_steps 10 \
  --save_steps 500 \
  --save_total_limit 2 \
  --eval_strategy steps \
  --eval_steps 500 \
  --bf16 \
  --gradient_checkpointing \
  --report_to none \
  --seed 18
```

Omit `--bf16` on hardware without BF16 support; `--fp16` is another option on
supported GPUs. Use `--use_cpu` for tiny CPU checks. Batch size and context length
must fit your hardware. Effective batch size is per-device batch size × gradient
accumulation steps × number of training processes.

Weights default to float32 for training stability; `--bf16`/`--fp16` select mixed
precision computation. `--model_dtype bfloat16` explicitly loads BF16 weights
to reduce memory usage, while `--model_dtype auto` follows the checkpoint dtype.
For FP16 mixed precision, keep float32 weights.

Omit `--labels` to train on every label. Use `--labels unsafe`, `--labels safe`,
or other combinations for separate experiments. Already split files from
`label_corpus.py --split_dir pt1_splits` work directly via
`--train_files pt1_splits/safe.jsonl pt1_splits/neutral.jsonl`.
Labels control document selection; only token IDs and attention masks enter the
causal model, with labels derived from token IDs for next-token prediction.

### Custom corpora and models

Local inputs can be JSON/JSONL, Parquet, CSV (a `text` column by default), or TXT
(one document per line). Multiple files and quoted globs are supported, with one
format per run. Compressed suffixes such as `.jsonl.gz` are supported by the
underlying Datasets loader. Use `--text_column content` for another column name;
`--label_column` selects the column used by optional `--labels` filtering.
Blank/null text is skipped and non-string text is rejected.

```bash
# Continued pretraining on custom local documents, with separate validation.
python pretrain.py \
  --model_name_or_path /path/to/model \
  --train_files 'data/train-*.jsonl' \
  --validation_files data/validation.jsonl \
  --text_column text \
  --output_dir outputs/custom \
  --block_size 2048 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --max_steps 1000 \
  --learning_rate 2e-5 \
  --report_to none

# Streaming a Hub dataset; no Arrow materialization of the full corpus.
python pretrain.py \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name allenai/dolma3_mix-150B-1025 \
  --train_split train \
  --streaming \
  --max_steps 1000 \
  --output_dir outputs/streaming \
  --per_device_train_batch_size 1 \
  --report_to none
```

`--dataset_config_name` selects a Hub configuration; `--validation_split`
selects its validation split. Streaming also works with local files, requires
`--max_steps`, and uses buffered document shuffling. For streaming evaluation,
provide explicit validation files/split; use `--max_eval_samples` to bound large
validation streams. `--max_train_samples` and `--max_eval_samples` limit
**documents**, before tokenization and packing. Non-streaming data uses Arrow
caching and optionally `--preprocessing_num_workers` for tokenization.

Change `--model_name_or_path` to any compatible text-only Transformers causal-LM
checkpoint/config, such as a Llama, Mistral, Qwen, Gemma, GPT-2, or GPT-NeoX
architecture supported by the installed Transformers version. This is not a
promise of support for every model: newer architectures may need updated
dependencies, gated checkpoints require Hub access, and custom implementations
may require the explicit opt-in `--trust_remote_code`. Use
`--tokenizer_name_or_path` or `--config_name_or_path` to override those sources,
and `--model_revision` to pin a revision. Encoder-decoder and multimodal
pretraining objectives are outside this script's scope.

### Tokenization, validation, and checkpoints

- Causal training tokenizes without chat templates or instruction formatting,
  appends EOS to each document, and packs documents into `--block_size` chunks.
  All tokens are targets, including EOS; only batch padding is ignored (`-100`).
  The model shifts labels internally. If the tokenizer has no PAD token, EOS
  serves as PAD; masking uses the attention mask so genuine EOS targets survive.
- Packing joins documents with EOS but allows attention across document
  boundaries. It is performed per preprocessing batch (default 1,000 documents),
  retains short tails, and reuses one context token for a one-token tail.
  Like standard chunked causal pretraining, the first token in each chunk has
  no preceding-token prediction. Use `--packing false` for one truncated document
  per example (at most `block_size - 1` content tokens plus EOS).
- `--validation_fraction` splits filtered **documents before packing**, using
  `--seed` (18 in the examples). It does not deduplicate identical documents;
  use independently curated validation files when necessary. Explicit validation
  sources cannot be combined with a validation fraction.
- Validation runs at the end whenever validation data is supplied. For periodic
  evaluation, set `--eval_strategy steps --eval_steps N`. Evaluation loss and
  perplexity are saved to `eval_results.json` (MLM perplexity, if used, reflects
  randomly masked tokens rather than causal perplexity).
- Final weights, tokenizer, metrics, Trainer state, and
  `pretraining_config.json` are saved in `--output_dir`. Trainer checkpoints
  include optimizer/scheduler state. A nonempty output directory automatically
  resumes its latest `checkpoint-*`; otherwise it is rejected. Use a new output
  directory for a new experiment, `--resume_from_checkpoint /path/to/checkpoint`
  to select a checkpoint, or `--overwrite_output_dir` to explicitly allow reuse.
  Exact stream replay depends on the dataset and shuffling remaining unchanged.

The script accepts the standard Hugging Face `TrainingArguments`, including
gradient accumulation, learning-rate schedules, mixed precision, DeepSpeed,
FSDP, and checkpoint settings. Launch distributed training with, for example:

```bash
torchrun --standalone --nproc_per_node=4 pretrain.py \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --train_files pt1_labeled_corpus.jsonl \
  --output_dir outputs/qwen-pt1-ddp \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --gradient_checkpointing \
  --bf16 \
  --report_to none
```

All arguments can alternatively be supplied as a single flat JSON object:
`python pretrain.py path/to/config.json`. Training always runs when the script
is invoked; `--do_train` is unnecessary. Optimizer, mixed-precision, and
distributed behavior follow the
[Transformers Trainer documentation](https://huggingface.co/docs/transformers/v5.17.0/en/main_classes/trainer);
streaming follows the [Datasets streaming API](https://huggingface.co/docs/datasets/v4.4.1/en/stream).

## Build augmented pretraining and question-only SFT datasets

To **add existing QA evidence to pretraining** and construct question-only SFT
with `safe`/`unsafe`/`dual_use`/`neutral` labels and train/validation/test splits,
use `build_qa_corpora.py`. See [the augmented QA corpus guide](docs/qa_augmented_corpora.md)
for sources, commands, token accounting, and the intentional exposure of SFT
validation/test evidence during pretraining. This produces a new release and
leaves the original corpora unchanged.

See [the HF publishing guide](docs/qa_hf_augmented_upload.md) for the augmented
pretraining folders, question-only SFT v2 default, and preserved context-based v1.

## QA supervised fine-tuning

To inspect a pretrained or SFT checkpoint before training further, use
`probe_model.py` for next-token predictions, passage continuation, answer
likelihoods, and closed-book QA. See [the diagnostic guide](docs/model_probes.md)
and `scripts/probe_model.slurm` for local/Slurm examples.

`sft.py` trains causal decoder models on the published question-only `input` /
`answer` data. It supports full fine-tuning or optional LoRA/quantized LoRA,
answer-only loss, published validation splits, label/source/exposure filters,
local or HF inputs, streaming, and standard checkpoint resumption.
Use a separate environment with `requirements-sft.txt`.
For the current v3 release, use `--qa_v3_dir /path/to/qa/v3/random
--qa_variant full` (or `safe` / `unsafe`). This loads only that subset's SFT
train/validation files and preserves test and RL holdouts. Download actual data
files first: a Git checkout may contain only LFS pointers. The HF default
configuration still selects v2.
See [the SFT guide](docs/sft.md) for commands and prompt/loss details, and
[the cleanup guide](docs/repository_cleanup.md) for files needed by the current
pipeline and the local archive of retired QA experiments.
