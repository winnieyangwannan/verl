# GRPO Trainer with Rich Feedback

This directory contains training scripts for GRPO with rich feedback reward functions, particularly for code generation tasks like LiveCodeBench.

## Contents

- `run_qwen3_5_9b_livecodebench.sh` - GRPO training for Qwen3.5-9B on LiveCodeBench

### Reward Functions

This script uses reward functions from `verl/utils/reward_score/feedback/`:
- `__init__.py` - Main entry point with `data_source` dispatcher
- `code.py` - Code execution and evaluation with test case feedback
- `math.py` - Math problem evaluation
- `gpqa.py` - GPQA evaluation
- `mcq.py` - Multiple choice question evaluation
- `mmlu_pro.py` - MMLU-Pro evaluation
- `tooluse.py` - Tool use evaluation

**Important**: Your parquet data must have a `data_source` column with value `"livecodebench"` (or `"code"`) for proper routing.

## Usage

### LiveCodeBench Training

```bash
# Set your data paths
export TRAIN_FILE="/path/to/livecodebench/train.parquet"
export TEST_FILE="/path/to/livecodebench/test.parquet"
export MODEL_PATH="/path/to/Qwen3.5-9B"

# Run training
bash examples/grpo_trainer_rich_feedback/run_qwen3_5_9b_livecodebench.sh
```

### Key Configuration Choices

The script uses these important settings for Qwen3.5 models:

| Parameter | Value | Reason |
|-----------|-------|--------|
| `use_remove_padding` | `False` | **CRITICAL** for Qwen3.5 compatibility (per PR #5381) |
| `use_kl_loss` | `False` | Allows more exploration, following SDPO recommendation |
| `max_prompt_length` | 2048 | Accommodate longer code prompts |
| `max_response_length` | 8192 | Allow full code solutions |
| `tensor_model_parallel_size` | 2 | TP=2 for 9B model |

### Reward Function

The `feedback/code.py` reward function:
- Executes generated code in a sandboxed environment
- Runs against provided test cases
- Returns pass rate and detailed feedback per test case
- Supports sparse rewards (pass all or fail) for test split
- Supports dense rewards (partial credit) for training

### Data Format

LiveCodeBench parquet files should contain:
- `prompt`: The problem description
- `solution`: Ground truth (JSON with test cases)
- `extra_info`: Dict with `split` ("train" or "test") and other metadata

## Extending

To add new evaluation tasks:

1. Create a new reward function in `feedback/`
2. Implement `compute_score(solution, ground_truth, extra_info)` → dict with `score` key
3. Update the training script to point to your reward function
