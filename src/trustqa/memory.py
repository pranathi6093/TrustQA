"""Keeping a small host's memory in check (the hosted demo shares about 2.7 GB with Streamlit).

* ``limit_malloc_arenas``: glibc gives every thread its own malloc arena; with the API, job and Streamlit threads
  freed model and batch memory stays reserved in many arenas. Two arenas keep it in one place.
* ``release_memory``: after a job, collect garbage and hand freed heap pages back to the OS (``malloc_trim``), so
  a finished upload or question does not keep its peak.
Both are no-ops where glibc is not available (Windows, macOS, musl).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import gc
from typing import Optional

from trustqa.logging_utils import get_logger

log = get_logger("memory")
_M_ARENA_MAX = -8
_libc = None


def _glibc():
    global _libc
    if _libc is None:
        try:
            name = ctypes.util.find_library("c")
            lib = ctypes.CDLL(name) if name else None
            _libc = lib if lib is not None and hasattr(lib, "malloc_trim") else False
        except OSError:
            _libc = False
    return _libc or None


def limit_malloc_arenas(n: int = 2) -> bool:
    lib = _glibc()
    if lib is None:
        return False
    ok = bool(lib.mallopt(_M_ARENA_MAX, n))
    log.info("malloc arenas limited to %d: %s", n, ok)
    return ok


def release_memory() -> None:
    gc.collect()
    lib = _glibc()
    if lib is not None:
        lib.malloc_trim(0)


def limit_torch_threads(n: Optional[int]) -> None:
    if not n:
        return
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(n)
    log.info("torch CPU threads limited to %d", n)
