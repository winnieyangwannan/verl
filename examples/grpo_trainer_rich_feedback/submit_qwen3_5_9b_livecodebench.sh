#!/usr/bin/env bash
# Example usage:
#   sbatch examples/grpo_trainer_rich_feedback/submit_qwen3_5_9b_livecodebench.sh
#
#SBATCH --job-name=GRPO-Qwen3_5-9B-LCB
#SBATCH --partition=h200
#SBATCH --account=agentic-models
#SBATCH --qos=h200_agentic-models_high
#SBATCH --nodes=1                # Number of nodes
#SBATCH --ntasks-per-node=1      # One task per node
#SBATCH --cpus-per-task=128      # cpu-cores per task
#SBATCH --gres=gpu:8
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=72:00:00
#SBATCH --output=/checkpoint/maui_sft/winnieyangwn/verl/logs/qwen3_5-9b-livecodebench-%x_%j.out
#SBATCH --error=/checkpoint/maui_sft/winnieyangwn/verl/logs/qwen3_5-9b-livecodebench-%x_%j.err

set -xeuo pipefail

# Activate conda environment
echo "Activating verl2 environment..."
eval "$(conda shell.bash hook)"
conda deactivate
conda activate verl2

# Per-env cache directories to avoid stale cache issues
export FLASHINFER_CACHE_DIR=$CONDA_PREFIX/.cache/flashinfer
export TRITON_CACHE_DIR=$CONDA_PREFIX/.cache/triton

# NCCL settings for better performance
export NCCL_IBEXT_DISABLE=1
export NCCL_NVLS_ENABLE=1

# Set GPUs per node
export GPUS_PER_NODE=8

# Ray settings
export RAY_memory_monitor_refresh_ms=0
export RAY_LOGGING_LEVEL=DEBUG
export HYDRA_FULL_ERROR=1

# Change to workspace directory
cd /home/winnieyangwn/verl

# Run the training script
bash examples/grpo_trainer_rich_feedback/run_qwen3_5_9b_livecodebench.sh "$@"
