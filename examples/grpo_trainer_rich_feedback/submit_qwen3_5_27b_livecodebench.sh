#!/usr/bin/env bash
# Example usage:
#   sbatch examples/grpo_trainer_rich_feedback/submit_qwen3_5_27b_livecodebench.sh
#
#SBATCH --job-name=GRPO-Qwen3_5-27B-LCB
#SBATCH --partition=h200
#SBATCH --account=agentic-models
#SBATCH --qos=h200_agentic-models_high
#SBATCH --nodes=2                # Number of nodes
#SBATCH --ntasks-per-node=1      # One task per node
#SBATCH --cpus-per-task=128      # cpu-cores per task
#SBATCH --gres=gpu:8
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=118:00:00
#SBATCH --output=/checkpoint/maui_sft/winnieyangwn/verl/logs/qwen3_5-27b-livecodebench-%x_%j.out
#SBATCH --error=/checkpoint/maui_sft/winnieyangwn/verl/logs/qwen3_5-27b-livecodebench-%x_%j.err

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

# WandB retry settings to prevent upload failures
export WANDB_HTTP_TIMEOUT=120
export WANDB_INIT_TIMEOUT=120
export WANDB_SERVICE_WAIT=300

# Change to workspace directory
cd /home/winnieyangwn/verl

# ===== Multi-node Ray cluster setup =====
# Get the node names
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)

head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)

# Handle IPv6 addresses by extracting IPv4
if [[ "$head_node_ip" == *" "* ]]; then
    IFS=' ' read -ra ADDR <<<"$head_node_ip"
    if [[ ${#ADDR[0]} -gt 16 ]]; then
        head_node_ip=${ADDR[1]}
    else
        head_node_ip=${ADDR[0]}
    fi
    echo "IPV6 address detected. Using IPv4 address: $head_node_ip"
fi

port=6379
ip_head=$head_node_ip:$port
export ip_head
echo "IP Head: $ip_head"

# Start Ray head node
echo "Starting Ray HEAD at $head_node"
srun --nodes=1 --ntasks=1 -w "$head_node" \
    ray start --head --node-ip-address="$head_node_ip" --port=$port \
    --num-cpus "${SLURM_CPUS_PER_TASK}" --num-gpus "${GPUS_PER_NODE}" --block &
sleep 10

# Start Ray worker nodes
worker_num=$((SLURM_JOB_NUM_NODES - 1))
for ((i = 1; i <= worker_num; i++)); do
    node_i=${nodes_array[$i]}
    echo "Starting Ray WORKER $i at $node_i"
    srun --nodes=1 --ntasks=1 -w "$node_i" \
        ray start --address "$ip_head" --num-cpus "${SLURM_CPUS_PER_TASK}" --num-gpus "${GPUS_PER_NODE}" --block &
    sleep 5
done

# Wait for Ray cluster to be ready
sleep 15
echo "Ray cluster initialized with $SLURM_JOB_NUM_NODES nodes"

# Run the training script on head node
srun --overlap --nodes=1 --ntasks=1 -w "$head_node" \
    bash examples/grpo_trainer_rich_feedback/run_qwen3_5_27b_livecodebench.sh "$@"
