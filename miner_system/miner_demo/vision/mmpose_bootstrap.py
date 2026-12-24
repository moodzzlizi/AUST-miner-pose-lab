from __future__ import annotations
import importlib.abc, importlib.machinery, os, sys, types
from pathlib import Path

_DONE=False

class _StubModule(types.ModuleType):
    def __getattr__(self,name):
        if name.startswith("__"): raise AttributeError(name)
        v=type(name,(),{}); setattr(self,name,v); return v

class _StubLoader(importlib.abc.Loader):
    def create_module(self,spec):
        m=_StubModule(spec.name); m.__file__="<stub %s>"%spec.name; m.__path__=[]; m.__spec__=spec; return m
    def exec_module(self,module): pass

class _StubFinder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=="mmcv.ops" or fullname.startswith("mmcv.ops.") or fullname=="mmcv._ext" or fullname.startswith("mmcv._ext."):
            return importlib.machinery.ModuleSpec(fullname,_StubLoader(),is_package=True)
        return None

def bootstrap_mmpose() -> None:
    """Put the vendored MMPose on sys.path and stub only unused mmcv CUDA ops.

    The vendored mmcv-lite has no compiled ops. The RTMPose SIMCC path needs no
    NMS/deform-conv ops, but some import-time symbols exist in mmdet. We never
    use this stub to run real ops; a real mmcv build is required for those.
    """
    global _DONE
    if _DONE: return
    here=Path(__file__).resolve()
    system_root=here.parents[2]  # miner_system
    vendor=system_root/".vendor"
    mpl=system_root/"runtime"/"mplconfig"
    mpl.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR",str(mpl))
    if str(vendor) not in sys.path: sys.path.insert(0,str(vendor))
    os.environ.setdefault("TORCH_HOME",str(system_root/".torch_home"))
    import mmcv  # noqa: F401
    if not any(isinstance(x,_StubFinder) for x in sys.meta_path):
        sys.meta_path.insert(0,_StubFinder())
    _DONE=True
