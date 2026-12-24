import os, sys, json, pathlib

print("cwd:", os.getcwd())
print("python:", sys.executable)
print("version:", sys.version.split()[0])

import numpy as np
import torch
import h5py
import torchlight

print("numpy:", np.__version__, np.__file__)
print("torch:", torch.__version__, torch.__file__)
print("h5py:", h5py.__version__, h5py.__file__)
print("h5py hdf5:", h5py.version.hdf5_version)
print("torchlight:", getattr(torchlight, "__version__", "n/a"), torchlight.__file__)

# h5py round trip
p = pathlib.Path(r"D:\kuangshan\stgcn_work\agent_env\h5py_smoke.h5")
with h5py.File(p, "w") as f:
    f.create_dataset("x", data=np.arange(12, dtype=np.float32).reshape(3, 4))
with h5py.File(p, "r") as f:
    arr = f["x"][:]
assert arr.shape == (3, 4) and float(arr.sum()) == 66.0
print("h5py roundtrip OK:", arr.shape, arr.dtype, float(arr.sum()))
try:
    p.unlink()
except OSError:
    pass

# torchlight import_class from st-gcn root
from torchlight import import_class
P = import_class("processor.processor.Processor")
print("import_class ->", P.__module__ + "." + P.__name__)

# torch sanity
x = torch.randn(2, 3)
print("torch cpu matmul OK:", tuple((x @ x.T).shape), bool(torch.isfinite(x.sum())))
print("torch cuda available:", torch.cuda.is_available())

import importlib.metadata as md
print("dist torchlight:", md.version("torchlight"))
print("dist h5py:", md.version("h5py"))
for name in ("torchlight", "h5py"):
    d = md.distribution(name)
    du = d.read_text("direct_url.json")
    print("direct_url", name + ":", du.strip() if du else "(none)")
