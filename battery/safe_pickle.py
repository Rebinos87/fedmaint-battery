"""Restricted unpickler for the HUST files.

Pickles can execute arbitrary code on load. The HUST files were scanned with
pickletools (no unpickling) and reference only numpy / pandas reconstruction
helpers, so only those are allowed here; anything else raises.
"""
import importlib
import io
import pickle

_ALLOWED_MODULES = {
    "numpy", "numpy.core.multiarray", "numpy._core.multiarray",
    "numpy.core.numeric", "numpy._core.numeric",
    "pandas.core.frame", "pandas.core.series",
    "pandas.core.internals.managers", "pandas.core.internals.blocks",
    "pandas.core.indexes.base", "pandas.core.indexes.range",
    "pandas._libs.internals",
}
_ALLOWED_BUILTINS = {"slice", "list", "dict", "tuple", "set", "frozenset"}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "builtins":
            if name in _ALLOWED_BUILTINS:
                return getattr(importlib.import_module(module), name)
        elif module in _ALLOWED_MODULES:
            return getattr(importlib.import_module(module), name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def safe_loads(data: bytes):
    return SafeUnpickler(io.BytesIO(data)).load()
