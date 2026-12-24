"""Runs that survive and keep their results (0.13.3).

* :func:`rss_mb` / :func:`peak_rss_mb`: memory of this process now and at its
  peak, in MB, without extra dependencies: resident size on Linux
  (``/proc``), the physical footprint on macOS (``task_info``), and
  ``getrusage``'s peak resident size (``peak_rss_mb`` reports the larger).
* :func:`write_checkpoint`: the readable checkpoint (front, history,
  separability report, diagnostics) as JSON and the resumable state as a
  pickle, each written to a temporary file and renamed, so a killed process
  leaves the previous checkpoint intact.
* :func:`read_state`: the resumable state, re-attached to the engine that
  resumes it.

The state pickle replaces the engine, open files and torch generators by
references (``persistent_id``): generators are restored from their state
tensors, the engine is the one passed to ``read_state``. Pickling reads
objects without touching any random stream, so writing a checkpoint does not
change the search.
"""

from __future__ import annotations

import io
import json
import math
import os
import pickle
import sys
import time
from typing import Any

import numpy as np

STATE_VERSION = 1


# -- memory ----------------------------------------------------------------------------------

_MAC = {"read": None}


def _mac_vm_info():
    """``task_info(TASK_VM_INFO)``: the physical footprint in MB.

    The physical footprint is what macOS counts against a process; the
    resident size also counts freed regions that malloc keeps as reusable,
    so it overstates memory in use (measured: 408 MB resident against 19 MB
    footprint after freeing a 400 MB array).
    """
    import ctypes

    if _MAC["read"] is None:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        u64, i32 = ctypes.c_uint64, ctypes.c_int32

        class VMInfo(ctypes.Structure):
            _fields_ = [("virtual_size", u64), ("region_count", i32), ("page_size", i32),
                        ("resident_size", u64), ("resident_size_peak", u64), ("device", u64),
                        ("device_peak", u64), ("internal", u64), ("internal_peak", u64),
                        ("external", u64), ("external_peak", u64), ("reusable", u64),
                        ("reusable_peak", u64), ("purgeable_volatile_pmap", u64),
                        ("purgeable_volatile_resident", u64), ("purgeable_volatile_virtual", u64),
                        ("compressed", u64), ("compressed_peak", u64), ("compressed_lifetime", u64),
                        ("phys_footprint", u64), ("min_address", u64), ("max_address", u64),
                        ("ledger_phys_footprint_peak", ctypes.c_int64)]

        lib.mach_task_self.restype = ctypes.c_uint32
        info = VMInfo()

        def read():
            count = ctypes.c_uint32(ctypes.sizeof(VMInfo) // 4)
            if lib.task_info(lib.mach_task_self(), 22, ctypes.byref(info), ctypes.byref(count)) != 0:
                return None
            return info.phys_footprint / 2 ** 20

        _MAC["read"] = read
    return _MAC["read"]()


def rss_mb() -> float:
    """Memory in use by this process now, in MB: resident size on Linux, the
    physical footprint on macOS (see :func:`_mac_vm_info`)."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/self/statm") as handle:
                pages = int(handle.read().split()[1])
            return pages * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
        if sys.platform == "darwin":
            value = _mac_vm_info()
            if value is not None:
                return value
    except Exception:  # noqa: BLE001 - fall back to the peak
        pass
    return peak_rss_mb()


def peak_rss_mb() -> float:
    """Peak resident size of this process so far (``ru_maxrss``), in MB.

    On macOS this counts reusable freed regions too, so it is an upper
    bound of the memory the process needed; :class:`MemoryGuard` also keeps
    the highest physical footprint it sampled.
    """
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2 ** 20 if sys.platform == "darwin" else peak / 2 ** 10


class MemoryGuard:
    """Resident-memory limit of ``run.max_memory_mb``, checked before each new candidate."""

    def __init__(self, limit_mb: float | None):
        self.limit = limit_mb
        self.checks = 0
        self.highest = 0.0

    def check_stop(self) -> bool:
        """True once memory in use exceeds the limit (never without a limit)."""
        if self.limit is None:
            return False
        self.checks += 1
        return self.sample() > self.limit

    def sample(self) -> float:
        """Memory in use now (:func:`rss_mb`); the highest value is kept."""
        now = rss_mb()
        self.highest = max(self.highest, now)
        return now


# -- pickling with references ---------------------------------------------------------------

class _Pickler(pickle.Pickler):
    def __init__(self, file, engine):
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.engine = engine

    def persistent_id(self, obj):  # noqa: D401
        import torch

        if obj is self.engine:
            return ("engine",)
        if isinstance(obj, torch.Generator):
            return ("generator", obj.get_state())
        if isinstance(obj, io.IOBase):
            return ("file",)
        from nsr_engine.recorder import CandidateRecorder

        if isinstance(obj, CandidateRecorder):
            return ("recorder",)
        return None


class _Unpickler(pickle.Unpickler):
    def __init__(self, file, engine):
        super().__init__(file)
        self.engine = engine

    def persistent_load(self, pid):
        import torch

        kind = pid[0]
        if kind == "engine":
            return self.engine
        if kind == "generator":
            generator = torch.Generator()
            generator.set_state(pid[1])
            return generator
        return None


def _atomic_write(path: str, data: bytes) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _plain(value: Any) -> Any:
    """JSON-safe copy (Counters and tuples become dicts and lists; non-finite as strings)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else str(v)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    return str(value)


def front_records(points) -> list:
    return [dict(equation=p.equation, nodes=p.complexity, score=p.score, theta=list(p.theta or ()),
                 n_free_consts=p.n_free_consts, worst_row=p.worst_row,
                 provenance=_plain(p.provenance)) for p in points]


def write_checkpoint(path: str, readable: dict, state: dict | None, engine) -> float:
    """Write ``path`` (JSON) and, with a state, ``path + '.state'``; return seconds taken."""
    started = time.perf_counter()
    if state is not None:
        # Streamed to the temporary file: no in-memory copy of the state.
        target = path + ".state"
        tmp = f"{target}.tmp{os.getpid()}"
        with open(tmp, "wb") as handle:
            _Pickler(handle, engine).dump(dict(version=STATE_VERSION, **state))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    _atomic_write(path, json.dumps(_plain(readable)).encode())
    return time.perf_counter() - started


def read_state(path: str, engine) -> dict:
    if not path.endswith(".state") and os.path.exists(path + ".state"):
        path = path + ".state"
    with open(path, "rb") as handle:
        state = _Unpickler(handle, engine).load()
    if state.get("version") != STATE_VERSION:
        raise ValueError(f"checkpoint state version {state.get('version')} is not {STATE_VERSION}")
    return state
