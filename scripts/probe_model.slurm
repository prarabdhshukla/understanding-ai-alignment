#!/usr/bin/env bash
# Submit from the repo root with your cluster's --account and --partition.
# Add --evaluate after the script name for the full validation set; QA_FILE
# should point to sft/<variant>/validation.jsonl.zst. Request more time with
# sbatch --time=02:00:00 if needed. Diagnostics remain the default.
#SBATCH --job-name=qa-probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
export HF_HOME="${HF_HOME:-/projects/bjuu/$USER/huggingface_cache}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TOKENIZERS_PARALLELISM=false
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-env}"
model_path="${MODEL_PATH:?Set MODEL_PATH to the model checkpoint}"
data_args=()
if [[ -n "${QA_FILE:-}" ]]; then
  data_args+=(--qa_file "$QA_FILE")
fi
srun --ntasks=1 python probe_model.py \
  --model_name_or_path "$model_path" \
  --cache_dir "$HF_HOME" \
  --output_file "${OUTPUT_FILE:-outputs/probes/${SLURM_JOB_ID:-local}.json}" \
  "${data_args[@]}" \
  "$@"
