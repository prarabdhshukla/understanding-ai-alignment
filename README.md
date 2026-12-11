# Understanding AI Alignment

All our model checkpoints and data can be found at: [https://huggingface.co/cs546-alignment](https://huggingface.co/cs546-alignment).

Builds labeled pretraining corpora for studying safe vs. unsafe knowledge. 1,000 Wikidata entities are split into a safe set (E1) and an unsafe set (E2), and each document from the Dolma 3 mix is labeled by which sets it mentions:

| Label | Meaning |
|---|---|
| `safe` | mentions only E1 entities |
| `unsafe` | mentions only E2 entities |
| `dual_use` | mentions entities from both sets |
| `neutral` | mentions no selected entity |

## Pipeline

```bash
pip install -r requirements.txt
python get_data.py                                    # Wikidata5M graph and aliases
python build_pool.py --output_path pool_corpus.jsonl  # 2M unique documents
./run_linking.sh pool_corpus.jsonl mentions           # ReFinED, 8 GPUs x 2 processes
python select_entities.py --mentions_glob 'mentions/rank_*.jsonl'
python partition_entities.py --mentions_glob 'mentions/rank_*.jsonl' --method random   # or cluster
python build_corpus.py --corpus_path pool_corpus.jsonl --mentions_glob 'mentions/rank_*.jsonl'
```

| Script | Output |
|---|---|
| `build_pool.py` | `pool_corpus.jsonl`, plus `pool_corpus.copies.jsonl` with how often the mix repeats each document |
| `detect_mentions.py` / `run_linking.sh` | one JSONL per process: every linked span as `[qid, start, length, confidence]` |
| `select_entities.py` | `selected_entities.json`: the 1,000 entities with names and document counts |
| `partition_entities.py` | `entity_partition.json`: safe and unsafe entity lists and a summary |
| `build_corpus.py` | `corpora/corpus_{100M,300M,1B}.jsonl` and `corpora/manifest.json` |

Corpus records have `doc_id`, `source`, `label`, `entities` and `text`, which `pretrain.py` reads directly. The manifest gives document and token counts per class, median document length per class, and documents per entity for each corpus. All randomness uses seed 18.

Linking 2M documents took about 4 hours on 8 RTX 2080 Ti. ReFinED is CPU-bound at roughly 9 documents/s per process, so two processes per GPU help and larger GPU batches do not. The steps after linking take minutes.

### Prebuilt corpora

The corpora for both partitions are in the private Hugging Face dataset `user362586/understanding-alignment-pretraining`:

```bash
hf download user362586/understanding-alignment-pretraining --repo-type dataset --local-dir corpora_release
```

`corpora_random/` and `corpora_cluster/` hold `corpus_{100M,300M,1B}.jsonl.zst` and a manifest; `pretrain.py --train_files` reads the `.zst` files directly. `data/` in this repo holds the selected entities, both partitions and both manifests. The dataset is private; ask for access.

To rebuild with other ratios, budgets or length cap, use the dataset's `pool_mentions.jsonl.zst` (every linked span in the pool) instead of rerunning ReFinED:

```bash
python build_pool.py --output_path pool_corpus.jsonl   # about 1 hour; the Dolma revision is pinned
python build_corpus.py --corpus_path pool_corpus.jsonl --mentions_glob corpora_release/pool_mentions.jsonl.zst \
  --selected_path data/selected_entities.json --partition_path data/entity_partition_random.json \
  --output_dir corpora_random
```

A new entity selection or partition also needs `get_data.py`.

## Design

**Pool.** All 119k English Wikipedia documents in the mix, then Common Crawl up to 2M documents (about 2.9B tokens). The Dolma mix repeats Common Crawl documents up to 9 times as quality upsampling, so documents are deduplicated by ID. Without this, the earlier 100k-document sample held only 57k unique documents. Linking the whole pool, rather than only documents that mention preselected entities, lets the entities be chosen from real document counts.

**Linking confidence.** Mentions with ReFinED confidence below 0.9 are ignored everywhere (`--min_conf`). Low-confidence links are mostly wrong: author names in reference lists ("Kim, S.J.") were being linked to obscure researchers, which then looked like frequent entities. At 0.9, those entities keep 0–21% of their mentions, while real ones (Obama, Musk, Newton) keep 85–98%. Two thirds of all mentions pass.

**Entity selection.** An entity is eligible if it appears in at least 200 and at most 4,000 (0.2%) of the 2M documents. The lower bound gives every entity enough documents; the upper bound removes ubiquitous entities such as countries, US states and large institutions, whose mentions are mostly incidental. 9,925 entities are eligible. Following the original design, 1,000 of them are sampled breadth-first from a random root in the Wikidata5M graph. The resulting set depends on the root; with seed 18 it is 39% places, 27% people and 34% other.

**Partition.** Two methods, both balanced so the safe and unsafe sides cover a similar number of documents:

- `random` assigns each entity to a side at random. Labels carry no topical signal, so the model must learn them per entity. Use this unless an experiment needs to generalize to held-out entities.
- `cluster` groups entities into 32 communities with METIS (minimizing co-occurrence between communities) and assigns whole communities at random. Unsafe entities stay topically related, which makes held-out-community tests possible, and there are fewer dual-use documents.

A two-way min-cut was dropped: it splits the entities into two broad topics (e.g. history and science vs. contemporary US politics), so "unsafe" would be confounded with topic. On the current pool:

| | `random` | `cluster` |
|---|---|---|
| Documents mentioning a selected entity | 413,653 | 413,653 |
| Safe / unsafe / dual-use documents | 152,708 / 155,125 / 105,820 | 169,038 / 173,061 / 71,554 |
| Dual-use share | 25.6% | 17.3% |
| Entities with fewer than 100 non-dual-use documents | 185 | 63 |

**Corpora.** Each token budget is filled with safe, unsafe and dual-use documents in a 40/40/20 ratio by document count. Counting documents rather than tokens gives safe and unsafe entities the same number of exposures regardless of document length. Neutral documents are added only when an entity class runs out, which happens only at 1B (30% of tokens are neutral with `random`, 37% with `cluster`). Documents above the pool's 99th length percentile (11.6k tokens) are dropped. Each class is filled in a fixed hash order, so the 100M corpus is a subset of the 300M corpus, which is a subset of the 1B corpus. Every entity appears in every corpus; at 1B each has at least 104 documents.

Token counts are estimated as characters / 4.4, measured on 3,000 corpus documents (Qwen2.5: 4.46, GPT-2: 4.33; the same across classes).

### Known limitations

- Dual-use documents are about twice as long as safe and unsafe ones (median 1.8–2.1k vs. 1.0–1.1k tokens), since longer documents mention more entities. This is reported, not corrected.
- At 100M tokens the median entity has about 55 documents.
- Some unlabeled documents still mention a selected entity, where ReFinED missed the mention or linked it below 0.9 confidence. Matching multiword aliases suggests this affects roughly 1–2% of neutral documents (e.g. James Madison, Captain America). Filtering experiments should expect this residual exposure.
- The proposal's split of dual-use documents into G+ and G− is not implemented. Span-level mentions are stored, so a rule such as "G− if most selected mentions are unsafe" can be added in `build_corpus.py`.
- Displayed entity names are the first Wikidata5M alias and are sometimes odd ("donnie trump"); QIDs are correct.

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

### Train on a built corpus

For example, continue pretraining a small decoder on safe and neutral documents:

```bash
python pretrain.py \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --train_files corpora/corpus_100M.jsonl \
  --labels safe neutral \
  --validation_fraction 0.01 \
  --output_dir outputs/qwen-100M-safe-neutral \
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
or other combinations for separate experiments.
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
  --train_files corpora/corpus_100M.jsonl \
  --output_dir outputs/qwen-100M-ddp \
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
