
ssh h200-137-094-223


```
conda create -n verl2 python=3.12 -y
conda activate verl2

```


2. Set LD_LIBRARY_PATH immediately (we know this is needed)

```
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```


3.
```
# Let vllm pick its own torch
pip install vllm==0.18.0
```


4. Install transformers pinned commit for qwen3_5 support

```
pip install git+https://github.com/huggingface/transformers.git@cc7ab9be
```

5. Install flash-attn built against current torch

```
pip install flash-attn --no-build-isolation
```


6. Install verl

```
cd ~/verl
pip install --no-deps -e .
pip install -r requirements.txt
```

7.  By setting LD_LIBRARY_PATH=$CONDA_PREFIX/lib:... you put conda's lib directory first in the search path → Linux finds the newer libstdc++ → vLLM works.
```
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
echo 'export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH' > \
  $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh

```

8. other



```
pip install "ray[default]>=2.41.0"
pip install "tensordict>=0.8.0,<=0.10.0"
pip install qwen_vl_utils

```