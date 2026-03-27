

# Env


- following the guide [here](https://verl.readthedocs.io/en/latest/start/install.html):

- 1. create conda env:

```
conda create -n verl python==3.12
conda activate verl
```


- 2. Then, execute the install.sh script  provided in verl:

```
# Or if you simply need to run with FSDP
USE_MEGATRON=0 bash scripts/install_vllm_sglang_mcore.sh
```

numba 0.61.2 requires numpy<2.3,>=1.24, but you have numpy 2.4.3, fix by:

```
pip install "numpy>=1.24,<2.3"
```


- 3. Install vllm 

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

- 5. Install verl itself

```
cd verl
pip install --no-deps -e .
```


- 6. test imports after everything is installed:

```
python -c "import verl; import vllm; import torch; print('all good')"
```


- 7. prepare dataset

```
python examples/data_preprocess/gsm8k.py --local_save_dir /checkpoint/maui_sft/winnieyangwn/verl/data/gsm8k
```