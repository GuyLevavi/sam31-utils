"""Test-only shim: lets the CUDA-only sam3 video code run on a CPU box (slowly).

Maps device "cuda" -> "cpu", drops pin_memory, and stubs a few torch.cuda queries.
Never import this in real runs.
"""
import functools
import inspect
import sys
import types
from types import SimpleNamespace

import torch

_REAL_DEVICE = torch.device


def _map(x):
    if isinstance(x, str) and x.startswith("cuda"):
        return "cpu"
    if isinstance(x, _REAL_DEVICE) and x.type == "cuda":
        return _REAL_DEVICE("cpu")
    return x


class _DevMeta(type):
    def __instancecheck__(cls, obj):
        return isinstance(obj, _REAL_DEVICE)

    def __call__(cls, *a, **k):
        a = tuple(_map(x) for x in a)
        if a and a[0] == "cpu" and len(a) > 1:
            a = a[:1]
        return _REAL_DEVICE(*a, **k)


class _Device(metaclass=_DevMeta):
    pass


def _wrap(fn):
    @functools.wraps(fn)
    def w(*a, **k):
        k.pop("pin_memory", None)
        if "device" in k:
            k["device"] = _map(k["device"])
        return fn(*a, **k)
    return w


class _TorchProxy(types.ModuleType):
    def __init__(self):
        super().__init__("torch")
        self._cache = {}

    def __getattr__(self, name):
        if name == "device":
            return _Device
        obj = getattr(torch, name)
        if inspect.isclass(obj) or isinstance(obj, types.ModuleType) or not callable(obj):
            return obj
        if name not in self._cache:
            self._cache[name] = _wrap(obj)
        return self._cache[name]


def install():
    torch.cuda.get_device_properties = lambda *a, **k: SimpleNamespace(
        major=8, minor=0, name="cpu-shim", total_memory=int(80e9), multi_processor_count=1)
    torch.cuda.empty_cache = lambda *a, **k: None
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.mem_get_info = lambda *a, **k: (int(70e9), int(80e9))
    torch.cuda.memory_allocated = lambda *a, **k: 0
    torch.cuda.memory_reserved = lambda *a, **k: 0
    torch.cuda.max_memory_allocated = lambda *a, **k: 0
    torch.cuda.reset_peak_memory_stats = lambda *a, **k: None
    torch.cuda.current_device = lambda *a, **k: 0
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.Tensor.pin_memory = lambda self, *a, **k: self
    _to = torch.Tensor.to

    def to(self, *a, **k):
        a = tuple(_map(x) for x in a)
        if "device" in k:
            k["device"] = _map(k["device"])
        return _to(self, *a, **k)
    torch.Tensor.to = to


def proxy_sam3_modules():
    proxy = _TorchProxy()
    n = 0
    for name, mod in list(sys.modules.items()):
        if (name.startswith("sam3") or name.startswith("sam31")) and getattr(mod, "torch", None) is torch:
            mod.torch = proxy
            n += 1
    return n
