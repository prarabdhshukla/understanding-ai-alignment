#!/usr/bin/env bash
# Submit from the repository root. Supply cluster-specific account/partition
# with sbatch --account=... --partition=... scripts/sft_v3.slurm.
#SBATCH --job-name=qa-sft-v3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

cd "${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HOME="${HF_HOME:-/projects/beiv/$USER/huggingface_cache}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

# Initialize Conda in this shell; conda init is a one-time interactive setup.
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-env}"

# Use the pretrained checkpoint matching this subset (full/safe/unsafe).
model_path="${MODEL_PATH:?Set MODEL_PATH to the pretrained model checkpoint}"
qa_variant="${QA_VARIANT:-full}"
qa_v3_dir="${QA_V3_DIR:?Set QA_V3_DIR to the downloaded qa/v3/random directory}"
model_name="$(basename -- "${model_path%/}")"
output_dir="${OUTPUT_DIR:-/work/nvme/beiv/$USER/checkpoints_qa_v3_${qa_variant}_${model_name}}"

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
  --cache_dir "$HF_HOME" \
  --prompt_format plain \
  --streaming \
  --max_seq_length 1024 \
  --max_steps 150 \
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
  --report_to none \
  --output_dir "$output_dir" \
  "$@"
