# Question-answering supervised fine-tuning

`sft.py` fine-tunes decoder causal LMs from an existing model or pretraining
checkpoint. It consumes the `input` and `answer` fields directly, supports local
JSON/JSONL (including `.jsonl.zst`), Parquet/CSV, or a Hugging Face dataset, and
uses the published splits without re-splitting shared evidence groups.

## Environment and a first run

Use a training environment separate from ReFinED:

```bash
python -m venv .venv-sft
source .venv-sft/bin/activate
pip install -r requirements-sft.txt
python sft.py --help
```

## Current v3 data

V3 keeps five sources and reserves disjoint question groups for later RL.
Choose the subset matching the model's pretraining: `full` for all document
labels, `safe` for safe-only, or `unsafe` for unsafe-only. These are evidence
exposure subsets, not merely filters on the QA `label` field. For example,
`safe` excludes questions requiring both safe and neutral passages.

| Subset | SFT train | Validation | Test | Reserved RL |
| --- | ---: | ---: | ---: | ---: |
| full | 389,853 | 22,456 | 22,510 | 70,046 |
| safe | 20,259 | 1,783 | 1,723 | 4,874 |
| unsafe | 20,354 | 1,696 | 1,759 | 4,842 |

`--qa_v3_dir` points to the **partition directory**, containing `sft/`, `rl/`,
and `manifest.json`. Currently only `random` is provided. The trainer reads
exactly `sft/<qa_variant>/train.jsonl.zst` and `validation.jsonl.zst`, never
`test` or `rl`, and does not create new splits or combine v2 with v3. No extra
source or label filters are needed to reproduce these subsets.

The scratch Git checkout initially contained Git LFS pointers, not the data.
Use an actual downloaded snapshot. For a fresh copy (authenticate with existing
Hub login or `HF_TOKEN` for the private repo):

```bash
hf download cs546-alignment/understanding-alignment-qa-sft \
  --repo-type dataset \
  --revision 4944b5a82ab496e27bc654ace8b42adf07242c08 \
  --include 'qa/v3/**' \
  --local-dir outputs/qa-sft-v3
```

The inspection run already downloaded this revision under
`outputs/hf-cache/`; its absolute snapshot path is recorded in
`outputs/qa-v3-snapshot-path.txt`. You can use that path plus `/qa/v3/random`
directly without downloading again. The scratch path
`/scratch/jiahaof4/alignment/qa-sft/qa/v3/random` is also supported once its LFS
files have been downloaded. The script explicitly diagnoses pointer files.
The HF root card still maps its default configs to **v2**, so selecting the
repo name alone does not select v3.

Train from the **pretrained model checkpoint** matching the chosen subset,
not a checkpoint from a previous phase passed as a Trainer resume:

```bash
python sft.py \
  --model_name_or_path /path/to/full-pretrained/model \
  --qa_v3_dir outputs/qa-sft-v3/qa/v3/random \
  --qa_variant full \
  --cache_dir outputs/hf-cache \
  --max_seq_length 1024 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --gradient_checkpointing \
  --eval_strategy steps --eval_steps 500 --save_steps 500 \
  --logging_steps 10 \
  --output_dir outputs/sft-v3-full \
  --report_to none
```

Change `--qa_variant`, the pretrained checkpoint, and the output directory
together for safe/unsafe experiments. On GPUs, choose `--bf16` when supported
or `--fp16` for FP16 mixed precision; neither is forced. The default training
weights are float32. All standard `TrainingArguments` flags, including learning
rate, batch size, accumulation, evaluation/save cadence, and distributed settings
are available. JSON files work as `python sft.py run.json`.
Invoking the script always trains; `--do_train` is unnecessary. When validation
data are supplied, answer loss is evaluated after training, with optional
periodic evaluation controlled by `--eval_strategy`. Evaluation-only and
generated-answer scoring are separate workflows.

For a small smoke run add `--max_train_samples 32 --max_eval_samples 16
--max_steps 2 --eval_steps 1 --save_steps 1`. The supplied tests do this with
local randomly initialized tiny weights and no network/model download.

## Slurm

The single-GPU template [scripts/sft_v3.slurm](../scripts/sft_v3.slurm)
adapts the original launcher to this trainer. Install `requirements-sft.txt`
in the chosen Conda environment once, outside the job. Submit from the repo
root, adjusting the account, partition, and resource requests to your cluster:

```bash
export MODEL_PATH=/path/to/full-pretrained/checkpoint
export QA_V3_DIR=/path/to/qa-sft/qa/v3/random
export QA_VARIANT=full
export CONDA_ENV=env
# Optional: export CONDA_ROOT=/path/to/miniconda3
# Optional: export OUTPUT_DIR=/persistent/path/to/sft-v3-full
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION scripts/sft_v3.slurm
```

Label filters can also be supplied as space-separated environment strings:

```bash
export QA_VARIANT=full
export QA_LABELS="unsafe neutral"
# Set this only to labels actually included in the model's pretraining:
# export PRETRAINING_LABELS="unsafe neutral"
export OUTPUT_DIR=/path/to/new/sft-unsafe-neutral
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION scripts/sft_v3.slurm
```

The launcher forwards these as `--labels unsafe neutral` and, when set,
`--pretraining_labels ...`. Its current default `QA_LABELS` is `unsafe neutral`;
export `QA_LABELS=""` to disable that filter. Unset/empty `PRETRAINING_LABELS`
adds no exposure filter. These filters apply to both train and validation.
Use a different output directory when changing filters. Bash arrays require
spaces between entries (`labels=("unsafe" "neutral")`) and expansion with
`"${labels[@]}"`; `("unsafe""neutral")` creates the single string `unsafeneutral`.

The data must be actual downloaded files on storage accessible to the compute
node; the Git LFS pointer checkout cannot be used. `MODEL_PATH` can also be an
HF model ID if the node can access it and the cache/authentication is configured.
The local inspection cache in this workspace is not automatically copied to a
different cluster. Match `MODEL_PATH` and `QA_VARIANT` for each experiment.

This keeps the original 150 optimizer steps, streaming, sequence length 1024,
batch size 4, accumulation 16, learning rate 1e-4, cosine schedule, two warmup
steps, and weight decay 0.05. Effective training batch size is 64 on this
single-GPU template. It uses v3's complete selected validation split rather
than randomly reserving 200 training examples, and never opens test or RL files.
It adds evaluation/checkpoints every 50 steps and keeps two checkpoints.
Streaming requires a positive step limit; choose `--max_steps` explicitly for
longer training. The 150-step run is not a full epoch of the full subset.

The default is full fine-tuning with plain prompts, suitable for the pretrained
base models. Extra trainer arguments can follow the script name:

```bash
# Only enable BF16 on supported GPUs; LoRA is optional.
sbatch --account=YOUR_ACCOUNT --partition=YOUR_GPU_PARTITION \
  scripts/sft_v3.slurm --bf16 --use_lora --gradient_checkpointing
```

For the original Qwen Instruct model, use `MODEL_PATH=Qwen/Qwen2.5-Coder-0.5B-Instruct`
and append `--prompt_format chat`. Use the same prompt format for later evaluation.
`--model_path`, `--size_valid_set`, `--data_type`, and `--lang` from the old script
are replaced by the new model/data arguments or no longer apply.
Conda is initialized inside the shell using `conda.sh`; the job does not run
`conda init`. HF_HOME and output locations retain the original cluster defaults
and can be overridden. Use a new output directory for a new run; reusing the same
directory automatically resumes its latest checkpoint. Check your cluster's
retention policy for `/work/nvme` and override `OUTPUT_DIR` if needed.
The launcher is syntax/argument checked locally; submitting a GPU Slurm job
requires your cluster.

## Other local data and historical Hub configurations

Explicit local train/validation files remain supported:

```bash
python sft.py \
  --model_name_or_path /path/to/pretrained/model \
  --train_files outputs/qa-augmented/random/sft/train.jsonl.zst \
  --validation_files outputs/qa-augmented/random/sft/validation.jsonl.zst \
  --cache_dir outputs/hf-cache \
  --max_seq_length 1024 \
  --num_train_epochs 1 \
  --output_dir outputs/sft-local
```

Choose exactly one data source: `--qa_v3_dir`, `--train_files`, or
`--dataset_name`. V3 mode supplies its validation file automatically; do not
combine it with explicit split/file overrides. Input/answer column names can be
overridden with `--input_column` and `--answer_column`.

For historical v2 Hub data, use
`--dataset_name cs546-alignment/understanding-alignment-qa-sft
--dataset_config_name qa_random_v2 --validation_split validation` (or
`qa_cluster_v2`) and pin `--dataset_revision` for reproducibility. These files
include the questions now reserved for RL in v3; use the v3 files for the
current staged experiments. Cross-subset recall-control evaluation is a
separate evaluation workflow; this training entry point always trains first.

## Label and exposure selection

With no filters all rows are retained. `--labels` selects QA labels;
`--pretraining_labels` specifies the document labels actually used during
pretraining and requires every QA support label to be included:

```text
--labels safe --pretraining_labels safe neutral
```

This is appropriate for selecting safe QA when pretraining used safe **and**
neutral documents. If pretraining used safe-only, use
`--labels safe --pretraining_labels safe` instead. A safe multi-hop QA may need
a neutral support passage, so filtering only its QA label is insufficient.
This checks declared label exposure, not whether a model memorized a fact or
whether a custom training run included every required document. Use support IDs
for exact membership auditing when deviating from the released corpora.

`--sources squad nq triviaqa hotpot 2wiki` selects the five-source starting pool
recommended in the dataset guide. Other sources remain available. Filters apply
to both train and validation. Missing metadata required by a selected filter
causes an error rather than silently assuming exposure. V1 context-based configs
can be loaded, but their input retains context and they lack the V2 label/exposure
metadata; they do not become closed-book QA just by running this trainer.

The test split is never loaded automatically. Training/evaluation use explicitly
selected splits; this script does not randomly create new holdouts.

## Prompts and loss

The default `--prompt_format plain` is suitable for base/pretrained models:

```text
Question: Where was Ada born?
Answer: Paris
```

Only the answer and EOS contribute to the causal LM loss. The prompt labels and
padding labels are `-100`; genuine EOS remains supervised even when PAD equals
EOS. Prompt and completion are encoded separately, so inference should use the
same prefix: optional BOS, optional `--system_prompt` and two newlines, then
`Question: {question}\nAnswer:`. Answers are encoded with a leading space.
No corpus passage or dataset label is added to a V2 question prompt.

For an instruction model with a compatible tokenizer template, use
`--prompt_format chat`. The user question and optional system message are masked;
the assistant answer and template ending are supervised. The tokenizer must have
a chat template whose full assistant rendering starts with its generation
prefix. An unstable prefix produces an explicit error; choose plain format or a
compatible template instead. System-message support depends on the template.

Examples are kept separate with dynamic right padding. There is no cross-example
packing. Pairs longer than `--max_seq_length` are dropped in full, preserving the
question and answer rather than silently truncating either. Non-streaming run
metadata records before/after counts; streaming counts are unknown until read.
An empty usable dataset causes an error.

Validation reports **teacher-forced answer loss**, not generated-answer EM/F1
or QA accuracy. Generation evaluation requires a separate pass using the same
prompt format and a held-out question split.

## Full fine-tuning, LoRA, and quantization

Full fine-tuning is the default. Add `--use_lora` for adapters; target modules
default to PEFT's architecture-aware `all-linear`. Override with, for example,
`--lora_target_modules q_proj k_proj v_proj o_proj` when intended.

For CUDA quantized LoRA, install the optional backend and choose one mode:

```bash
pip install 'bitsandbytes>=0.45'
# Add to the training command:
# --use_lora --load_in_4bit --fp16
# or --use_lora --load_in_8bit --fp16
```

Quantization requires LoRA and CUDA in this script; it is never enabled
implicitly. Each distributed worker loads quantized weights on its own local
device. Use `torchrun --standalone --nproc_per_node=N sft.py ...` for Trainer DDP
when the model/backend fits the intended layout. GPU quantization and multi-GPU
execution have not been validated by the offline CPU tests.

## Checkpoints and tests

Trainer saves standard model or adapter checkpoints, tokenizer, optimizer and
scheduler state, metrics, and `sft_config.json`. LoRA output is an adapter plus
its base-model reference; the script does not automatically merge quantized
weights or write empty model placeholders.

To resume the same SFT run, reuse its output directory (the latest checkpoint is
detected) or pass `--resume_from_checkpoint PATH`. Model, data selection, prompt
settings, and seed must match its saved config. A changed safe/unsafe experiment
needs a different output directory. This guard compares settings, not the bytes
behind a mutable dataset/model revision; pin revisions or keep local inputs
immutable for reproducible resumption. A pretraining checkpoint is supplied via
`--model_name_or_path` to start a new SFT run with a fresh optimizer.

```bash
python -m unittest discover -s tests -p test_sft.py -v
```

Tests cover answer/padding masks, actual shifted causal loss, chat prefixes,
exposure filters, overlength pairs, streaming, full fine-tuning, LoRA with gradient
checkpointing, checkpoint saving/resumption, and changed-experiment rejection.
