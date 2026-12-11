#!/bin/bash
#SBATCH --mem=20g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16    # <- match to OMP_NUM_THREADS
#SBATCH --partition=gpuA40x4      # <- or one of: gpuA100x4 gpuA40x4 gpuA100x8 gpuMI100x8
#SBATCH --account=bjuu-delta-gpu    # <- match to a "Project" returned by the "accounts" command
#SBATCH --job-name=qa-sft
#SBATCH --time=00:30:00      # hh:mm:ss for the job
#SBATCH -e outputs/sft-%j.err
#SBATCH -o outputs/sft-%j.out
### GPU options ###
#SBATCH --gpus-per-node=1
##SBATCH --gpu-bind=none     # <- or closest

set -euo pipefail

cd "${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HOME="${HF_HOME:-/projects/bjuu/$USER/huggingface_cache}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT=alignment-qa-sft

# Initialize Conda in this shell; conda init is a one-time interactive setup.
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate alignment

# Use the pretrained checkpoint matching this subset (full/safe/unsafe).
model_path="cs546-alignment/llama-190m-random-qa-1B-safe"
qa_variant="full"
labels=("safe" "neutral")
qa_v3_dir="/projects/bjuu/jiahaof4/understanding-alignment-qa-sft/qa/v3/random"
model_name="$(basename -- "${model_path%/}")"
output_dir="/projects/bjuu/$USER/checkpoints_qa_v3_${qa_variant}_${model_name}"

# One Slurm task owns the allocated GPU and launches one training worker.
# Additional sft.py arguments can follow the script name at submission,
# e.g. sbatch ... scripts/sft_v3.slurm --bf16 --use_lora.
srun --ntasks=1 python -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node=1 \
  sft.py \
  --model_name_or_path "$model_path" \
  --qa_v3_dir "$qa_v3_dir" \
  --qa_variant "$qa_variant" \
  --labels "${labels[@]}" \
  --cache_dir "$HF_HOME" \
  --prompt_format plain \
  --streaming \
  --max_seq_length 1024 \
  --max_steps 8000 \
  --per_device_train_batch_size 4 \
  --per_device_eval_batch_size 4 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 \
  --lr_scheduler_type cosine \
  --warmup_steps 2 \
  --weight_decay 0.05 \
  --eval_strategy steps \
  --eval_steps 50 \
  --save_steps 50 \
  --save_total_limit 2 \
  --logging_steps 10 \
  --report_to wandb \
  --run_name "qa-sft-v3-${qa_variant}-${model_name}" \
  --output_dir "$output_dir" \
  "$@"
