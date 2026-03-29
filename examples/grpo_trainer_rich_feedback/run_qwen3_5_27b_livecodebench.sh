#!/bin/bash
# GRPO training script for LiveCodeBench with Qwen3.5-27B
# Uses rich feedback reward function from feedback/code.py
#
# Key configurations for Qwen3.5:
#   - use_remove_padding=False  (CRITICAL for Qwen3.5 compatibility per PR #5381)
#   - use_kl_loss=False         (following SDPO recommendation)
#   - max_prompt_length=2048, max_response_length=8192 (for code generation)
#   - gen_tp=4                  (increased tensor parallelism for 27B model)
#
# Usage:
#   bash examples/grpo_trainer_rich_feedback/run_qwen3_5_27b_livecodebench.sh
#
# Environment variables you may want to set:
#   TRAIN_FILE  - path to LiveCodeBench training parquet
#   TEST_FILE   - path to LiveCodeBench test parquet
#   MODEL_PATH  - path to Qwen3.5-27B model weights

set -x

# vLLM configuration
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_LOGGING_LEVEL=DEBUG

# Fix libstdc++ version mismatch: prioritize conda's libstdc++.so over system version
# to avoid GLIBCXX_* symbol errors when loading compiled extensions
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# Disable optional Triton kernels and use V0 engine (more stable)
export VLLM_NO_OSS_TRITON=1
export VLLM_USE_V1=0

# Save wandb artifacts under /checkpoint instead of home
export WANDB_DIR=/checkpoint/maui_sft/winnieyangwn/verl/wandb
export WANDB_CACHE_DIR=/checkpoint/maui_sft/winnieyangwn/verl/wandb/.cache

# Project configuration
project_name='GRPO-Qwen3_5-LiveCodeBench'
exp_name='Qwen3_5-27B-LCB'

# Hardware configuration
gen_tp=4                    # Tensor parallelism for generation (increased for 27B)
sp_size=1                   # Sequence parallel size

# Engine selection (vllm or sglang)
ENGINE=${1:-vllm}

# Paths configuration
RAY_DATA_HOME=${RAY_DATA_HOME:-"/checkpoint/maui_sft/winnieyangwn/verl"}
MODEL_PATH=${MODEL_PATH:-"/checkpoint/agentic-models/winnieyangwn/models/Qwen3.5-27B"}
CKPTS_DIR=${CKPTS_DIR:-"${RAY_DATA_HOME}/ckpts/${project_name}/${exp_name}"}

# Data paths - LiveCodeBench v6 dataset
TRAIN_FILE=${TRAIN_FILE:-"/checkpoint/agentic-models/winnieyangwn/SDPO/datasets/lcb_v6/train.parquet"}
TEST_FILE=${TEST_FILE:-"/checkpoint/agentic-models/winnieyangwn/SDPO/datasets/lcb_v6/test.parquet"}

# Working directory and runtime
WORKING_DIR=${WORKING_DIR:-"${PWD}"}
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}

# Reward function configuration
# Use feedback/__init__.py which has the correct wrapper with data_source parameter
REWARD_FN_PATH="${WORKING_DIR}/verl/utils/reward_score/feedback/__init__.py"
REWARD_FN_NAME="compute_score"

# Logging
start_time=$(date +%Y%m%d)_$(date +%H%M%S)
LOGS_DIR=${LOGS_DIR:-"${RAY_DATA_HOME}/logs"}

mkdir -p ${LOGS_DIR}

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.train_batch_size=64 \
    data.max_prompt_length=2048 \
    data.max_response_length=8192 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.shuffle=False \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    `# CRITICAL: use_remove_padding=False for Qwen3.5 compatibility (per PR #5381)` \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    `# Disable KL loss following SDPO recommendation for better exploration` \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=16 \
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True \
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True \
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True \
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.actor.fsdp_config.offload_policy=True \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$sp_size \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=$sp_size \
    actor_rollout_ref.ref.use_torch_compile=False \
    actor_rollout_ref.ref.fsdp_config.offload_policy=True \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.ignore_eos=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    `# max_model_len should accommodate max_prompt_length + max_response_length + buffer` \
    actor_rollout_ref.rollout.max_model_len=12288 \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    `# Validation sampling: n=16 for pass@16 / mean@16 evaluation` \
    actor_rollout_ref.rollout.val_kwargs.n=16 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    `# Buffer size (MB) for weight transfer to vLLM. Increased for 27B model tensors.` \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=6144 \
    `# Custom reward function for code evaluation with rich feedback` \
    reward.custom_reward_function.path="${REWARD_FN_PATH}" \
    reward.custom_reward_function.name="${REWARD_FN_NAME}" \
    algorithm.use_kl_in_reward=False \
    trainer.use_legacy_worker_impl=auto \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=2 \
    trainer.balance_batch=False \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.resume_from_path=/checkpoint/maui_sft/winnieyangwn/verl/ckpts/ \
    trainer.val_before_train=True \
    trainer.save_freq=50 \
    trainer.test_freq=5 \
    trainer.total_epochs=15 $@ 2>&1 | tee ${LOGS_DIR}/qwen3_5-27b-livecodebench-${start_time}.log
