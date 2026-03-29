

# Create Env and Install Packages



1. create conda env:

- following the guide [here](https://verl.readthedocs.io/en/latest/start/install.html):


```
conda create -n verl python==3.12
conda activate verl
```


2. Then, execute the install.sh script  provided in verl:

```
# Or if you simply need to run with FSDP
USE_MEGATRON=0 bash scripts/install_vllm_sglang_mcore.sh
```

numba 0.61.2 requires numpy<2.3,>=1.24, but you have numpy 2.4.3, fix by:

```
pip install "numpy>=1.24,<2.3"
```


3. Install vllm 

```
pip install vllm==0.18.0
```

-  After upgrading, check everything still works:

```
bashpip show vllm  # confirm 0.18.0
python -c "import vllm; print(vllm.__version__)"
python -c "import torch; print(torch.__version__)"
```

4. install transformers

```
pip install git+https://github.com/huggingface/transformers.git@cc7ab9be
```

- check if qwen3.5 is supported by transformers

```
python -c "from transformers import AutoConfig; AutoConfig.for_model('qwen3_5')"
```

5. Install flash attention


- This will take a while (10-20 minutes) since it compiles from source.
- **flash-attention and related CUDA packages must be installed on a node with GPU/CUDA access. They compile CUDA kernels during installation**.

```
pip uninstall flash-attn -y
pip install flash-attn --no-build-isolation
pip install flash-linear-attention 
```

- Note: `causal-conv1d` requires matching CUDA versions. If your cluster CUDA doesn't match PyTorch's CUDA, skip it - the fallback works fine.





6. Install verl itself

```
cd verl
pip install --no-deps -e .
```


7. test imports after everything is installed:

```
python -c "import verl; import vllm; import torch; print('all good')"
```


8. Setup wandb for tracking

```
wandb login
```


9. prepare dataset

```
python examples/data_preprocess/gsm8k.py --local_save_dir /checkpoint/maui_sft/winnieyangwn/verl/data/gsm8k
```


# Training Tips

- Flash Attention dtype warnings are harmless - ignore them (verl doesn't support `model.dtype` config)
- If vLLM worker crashes during initialization, try:
  - `actor_rollout_ref.rollout.enforce_eager=True` (disable CUDA graph compilation)
  - `actor_rollout_ref.rollout.gpu_memory_utilization=0.4` (reduce memory pressure)
- Use `trainer.logger='["console","wandb"]'` for experiment tracking


# Troubleshooting

## libstdc++ version error (CXXABI_1.3.15 not found)

If you see this error:
```
ImportError: /lib/x86_64-linux-gnu/libstdc++.so.6: version `CXXABI_1.3.15' not found
```

Or crashes like `std::length_error: vector::reserve` / `std::bad_alloc`, the system's libstdc++ is too old.

**Fix:**

1. Set LD_LIBRARY_PATH to use conda's libstdc++:
```bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

2. Add to your shell profile (~/.bashrc or ~/.zshrc) for persistence:
```bash
echo 'export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH' >> ~/.bashrc
```

3. For Ray workers, this has been added to `verl/trainer/runtime_env.yaml`:
```yaml
env_vars:
  LD_LIBRARY_PATH: "/storage/home/winnieyangwn/miniforge3/envs/verl/lib"
```

**Note:** If using a different conda env path, update the path in runtime_env.yaml accordingly.


4. When vLLM 0.18.0 was installed it pulled in triton 3.6.0, but the triton kernels in vLLM expect a different triton API. Fix by downgrading triton:
bashpip install triton==3.2.0