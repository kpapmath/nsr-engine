"""Worker processes for the numeric parts of a batch (0.13.4, ``RunConfig.workers``).

Only constant fitting runs in the workers: the screen fit of a new structure
(compile, checks, starts, :func:`nsr_engine.progressive.screen`) and the
iterations of a promotion (:func:`nsr_engine.progressive.advance`). Exports,
node counts, rewards and the policy stay in the main process.

A fit depends only on its structure, its starting state and the data (random
starts are seeded from the tokens), so results do not depend on which worker
ran a task or in which order tasks finished. Results are returned in task
order; the counters a task changed are returned as differences and added in
the main process in task order, so ``workers=1`` and ``workers=k`` give the
same tokens, fits and counters.

Workers are plain ``python -m nsr_engine._fit_pool`` processes speaking
length-prefixed pickles over their standard input and output. (The
``multiprocessing`` spawn method would re-import the caller's main module;
fork is unsafe on macOS once torch is loaded.)
"""

from __future__ import annotations

import os
import pickle
import selectors
import struct
import subprocess
import sys
from collections import Counter

import numpy as np

_HEADER = struct.Struct("<Q")


def _write(handle, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    handle.write(_HEADER.pack(len(data)))
    handle.write(data)
    handle.flush()


def _read(handle):
    head = handle.read(_HEADER.size)
    if len(head) < _HEADER.size:
        raise EOFError("worker closed its output")
    (size,) = _HEADER.unpack(head)
    data = handle.read(size)
    if len(data) < size:
        raise EOFError("worker closed its output")
    return pickle.loads(data)


class FitEngine:
    """The engine settings a constant fit reads, without the policy or caches."""

    _FIELDS = ("random_state", "n_random_starts", "const_screen_starts", "search_max_free_consts",
               "const_fit_rows", "pow_domain", "score_metric", "const_optimizer", "constant_fit",
               "const_fit_max_nfev")

    def __init__(self, engine):
        for name in self._FIELDS:
            setattr(self, name, getattr(engine, name))
        self._features = list(engine._features)
        self._programs = {}

    def _compile(self, key):
        if key not in self._programs:
            from nsr_engine.freeconst import compile_prefix

            self._programs[key] = compile_prefix(key, features=self._features, pow_domain=self.pow_domain)
        return self._programs[key]

    def _starts(self, key, m):
        import zlib

        from nsr_engine.freeconst import default_starts

        seed = (zlib.crc32(" ".join(key).encode()) + self.random_state) % (2 ** 32)
        return default_starts(m, self.n_random_starts, np.random.default_rng(seed))


def worker_context(ctx):
    """A copy of ``ctx`` with what fits read, fresh counters and no recorder."""
    from nsr_engine.freeconst import FitStats
    from nsr_engine.guided import Context

    w = object.__new__(Context)
    for name in ("config", "arity", "X_raw", "y_raw", "features", "x_scale", "y_scale", "arrays",
                 "y", "objective_raw", "objective", "sign", "n", "fit_subset", "reserve"):
        setattr(w, name, getattr(ctx, name, None))
    if ctx.fit_subset is not None:
        w.fit_arrays, w.fit_y = ctx.fit_arrays, ctx.fit_y
    w.raw_arrays = {}
    w.engine = FitEngine(ctx.engine)
    w.stats = FitStats()
    w.separation = None
    w.recorder = None
    w.deadline = None
    w.started = 0.0
    w.searching = True
    w.data_fp = None
    w.rejections = {stage: Counter() for stage in ctx.rejections}
    w.recovered_starts = 0
    w.start_families = {k: Counter() for k in ctx.start_families}
    return w


# -- counters: differences of a task, added in the main process ------------------------------

def _counters(ctx) -> dict:
    return dict(extra=dict(ctx.stats.extra), n_fits=ctx.stats.n_fits, seconds=ctx.stats.seconds,
                rejections={k: Counter(v) for k, v in ctx.rejections.items()},
                families={k: Counter(v) for k, v in ctx.start_families.items()},
                recovered=ctx.recovered_starts)


def _delta(before: dict, after: dict) -> dict:
    extra = {k: v - before["extra"].get(k, 0) for k, v in after["extra"].items()
             if v != before["extra"].get(k, 0)}
    rej = {k: dict(after["rejections"][k] - before["rejections"].get(k, Counter()))
           for k in after["rejections"]}
    fam = {k: dict(after["families"][k] - before["families"].get(k, Counter())) for k in after["families"]}
    return dict(extra=extra, n_fits=after["n_fits"] - before["n_fits"],
                seconds=after["seconds"] - before["seconds"],
                rejections={k: v for k, v in rej.items() if v}, families={k: v for k, v in fam.items() if v},
                recovered=after["recovered"] - before["recovered"])


def merge(ctx, delta: dict) -> None:
    """Add a task's counter differences to the main context."""
    extra = ctx.stats.extra
    for k, v in delta["extra"].items():
        extra[k] = extra.get(k, 0) + v
    ctx.stats.n_fits += delta["n_fits"]
    ctx.stats.seconds += delta["seconds"]
    for k, v in delta["rejections"].items():
        ctx.rejections[k].update(v)
    for k, v in delta["families"].items():
        ctx.start_families[k].update(v)
    ctx.recovered_starts += delta["recovered"]


# -- tasks -----------------------------------------------------------------------------------

def run_task(ctx, task):
    """Run one task on ``ctx``; return its result and its counter differences."""
    from nsr_engine import guided

    before = _counters(ctx)
    kind = task[0]
    if kind == "fit":
        _, key, fingerprint, attempt, sampled, hint, linear, vp = task
        entry = guided.Entry(key, fingerprint, attempt)
        entry.sampled = sampled
        guided._fit_only(ctx, entry, hint, linear, vp)
        result = (entry.state, entry.report, entry.reason)
    elif kind == "advance":
        _, key, state, iterations, full, rebase = task
        result = guided._advance_task(ctx, key, state, iterations, full, rebase)
    else:
        raise ValueError(f"unknown task {kind!r}")
    return result, _delta(before, _counters(ctx))


class FitPool:
    """``workers`` subprocesses holding a copy of the fit context."""

    def __init__(self, ctx, workers: int):
        import nsr_engine

        self.workers = []
        root = os.path.dirname(os.path.dirname(os.path.abspath(nsr_engine.__file__)))
        env = dict(os.environ)
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS"):
            env.setdefault(name, "1")
        payload = worker_context(ctx)
        from nsr_engine import export_guard, relative

        settings = dict(lp_options=dict(relative.LP_OPTIONS), budget=export_guard.MODE["budget"],
                        lp_direct=relative.LP_DIRECT["on"])
        for _ in range(workers):
            proc = subprocess.Popen([sys.executable, "-m", "nsr_engine._fit_pool"], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, env=env)
            _write(proc.stdin, ("init", payload, settings))
            self.workers.append(proc)
        for proc in self.workers:
            if _read(proc.stdout) != "ready":
                raise RuntimeError("fit worker failed to start")

    def map(self, tasks: list) -> list:
        """Results of ``tasks`` in order (each worker takes the next task when free)."""
        results = [None] * len(tasks)
        if not tasks:
            return results
        selector = selectors.DefaultSelector()
        pending = list(range(len(tasks)))[::-1]
        busy = {}
        for proc in self.workers:
            if not pending:
                break
            i = pending.pop()
            _write(proc.stdin, ("task", tasks[i]))
            busy[proc.stdout.fileno()] = (proc, i)
            selector.register(proc.stdout, selectors.EVENT_READ)
        try:
            while busy:
                for key, _ in selector.select():
                    proc, i = busy.pop(key.fd)
                    status, value = _read(proc.stdout)
                    if status == "error":
                        raise RuntimeError(f"fit worker failed: {value}")
                    results[i] = value
                    if pending:
                        j = pending.pop()
                        _write(proc.stdin, ("task", tasks[j]))
                        busy[key.fd] = (proc, j)
                    else:
                        selector.unregister(proc.stdout)
        finally:
            selector.close()
        return results

    def close(self) -> None:
        for proc in self.workers:
            try:
                _write(proc.stdin, ("stop",))
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
        for proc in self.workers:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        self.workers = []


def _serve() -> None:
    import traceback

    inp, out = sys.stdin.buffer, sys.stdout.buffer
    # Anything printed by library code must not corrupt the protocol.
    sys.stdout = sys.stderr
    ctx = None
    while True:
        try:
            message = _read(inp)
        except EOFError:
            return
        if message[0] == "stop":
            return
        if message[0] == "init":
            _, ctx, settings = message
            from nsr_engine import export_guard, relative

            relative.LP_OPTIONS.clear()
            relative.LP_OPTIONS.update(settings["lp_options"])
            relative.LP_DIRECT["on"] = settings.get("lp_direct", False)
            export_guard.MODE["budget"] = settings["budget"]
            _write(out, "ready")
            continue
        try:
            _write(out, ("ok", run_task(ctx, message[1])))
        except Exception:  # noqa: BLE001 - reported to the main process
            _write(out, ("error", traceback.format_exc()))


if __name__ == "__main__":
    _serve()
