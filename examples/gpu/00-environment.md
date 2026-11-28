# Environment check — Python, PyTorch, and device

Every Deep ++ model runs on **CPU by default** (`device=None` resolves to `"cpu"`), so
results are reproducible and CI never needs a GPU. CUDA is opt-in through the `device`
argument. The R adapters in `daltoolboxdp` use the same Python classes through
`reticulate`; in R, select the interpreter with `reticulate::use_python()` or
`RETICULATE_PYTHON` before loading the package.


```python
import sys

import torch

import pydaltoolboxdp

print("python:", sys.executable)
print("torch:", torch.__version__)
print("pydaltoolboxdp:", pydaltoolboxdp.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
```

    python: C:\Python\python.exe
    torch: 2.9.0+cpu
    pydaltoolboxdp: 0.6.0
    cuda available: False
    

## Default device and explicit opt-in


```python
from sklearn.datasets import load_iris

from pydaltoolboxdp import TorchClaMlp

iris = load_iris(as_frame=True).frame.rename(columns={"target": "class"})
iris["class"] = iris["class"].map(dict(enumerate(load_iris().target_names)))
levels = list(load_iris().target_names)

cpu_model = TorchClaMlp(
    "class", levels, input_size=4, hidden_sizes=[8], epochs=20, random_state=1,
).fit(iris)
print("default device:", cpu_model.device_)

device = "cuda:0" if torch.cuda.is_available() else "cpu"
model = TorchClaMlp(
    "class", levels, input_size=4, hidden_sizes=[8], epochs=20,
    random_state=1, device=device,
).fit(iris)
print("requested device:", model.device_)
```

    default device: cpu
    

    requested device: cpu
    

Set `CUDA_VISIBLE_DEVICES=""` before starting Python to hide every GPU, or
`CUDA_VISIBLE_DEVICES=0` to expose only the first one. GPU results may differ from CPU
results in the last floating-point digits; parity gates are always run on CPU.
