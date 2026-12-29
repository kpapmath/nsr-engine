"""Exclusive per-stage wall-clock timers (0.13.4 Stage 1).

A section is entered with ``with section("lp"):``. Sections nest; the time
spent in a section is charged to its full path (``"evaluate/fit/lp"``),
*excluding* the time of sections nested inside it. The paths of one run
therefore add up to the time the run spent inside any section, and
:func:`table` reports the rest of the wall time as ``other``.

The timers only read ``time.perf_counter``: they draw from no random stream
and change no decision of the search. They are always on; one section costs
about a microsecond.
"""

from __future__ import annotations

import time
from collections import Counter
from contextlib import contextmanager

_clock = time.perf_counter


class Timers:
    def __init__(self):
        self.seconds: Counter = Counter()   # exclusive seconds by path
        self.calls: Counter = Counter()     # entries by path
        self.stack: list[str] = []
        self.paths: list[str] = []
        self.last = _clock()

    def push(self, name: str) -> None:
        now = _clock()
        if self.paths:
            self.seconds[self.paths[-1]] += now - self.last
        self.stack.append(name)
        path = name if not self.paths else self.paths[-1] + "/" + name
        self.paths.append(path)
        self.calls[path] += 1
        self.last = now

    def pop(self) -> None:
        now = _clock()
        self.seconds[self.paths.pop()] += now - self.last
        self.stack.pop()
        self.last = now

    def snapshot(self) -> Counter:
        """Exclusive seconds by path, including the open sections up to now."""
        out = Counter(self.seconds)
        if self.paths:
            out[self.paths[-1]] += _clock() - self.last
        return out

    def reset(self) -> None:
        self.__init__()


TIMERS = Timers()


@contextmanager
def section(name: str):
    TIMERS.push(name)
    try:
        yield
    finally:
        TIMERS.pop()


def timed(name: str):
    """Decorator: run the function inside ``section(name)``."""
    def wrap(fn):
        import functools

        @functools.wraps(fn)
        def inner(*args, **kwargs):
            TIMERS.push(name)
            try:
                return fn(*args, **kwargs)
            finally:
                TIMERS.pop()
        return inner
    return wrap


def unwind(depth: int) -> None:
    """Close open sections down to ``depth`` (after a ``break`` out of a batch)."""
    while len(TIMERS.stack) > depth:
        TIMERS.pop()


def since(before: Counter) -> dict:
    """Exclusive seconds by path accumulated after ``before`` (a snapshot)."""
    now = TIMERS.snapshot()
    return {k: v - before.get(k, 0.0) for k, v in now.items() if v - before.get(k, 0.0) > 0}


# Rows of the per-stage table. A path is classified by its context first
# (fits inside the child search, least-squares proposals, start screening,
# the final polish), then by its leaf.
_ROWS = {
    "sample": "sampling", "cp_als": "cp_targets", "cp_refine": "cp_targets",
    "lp": "fit_lp", "jacobian": "fit_jacobian", "residual": "fit_line_search",
    "starts": "fit_starts", "fit": "fit_other", "evaluate": "evaluate_other",
    "guard": "export_guard", "export": "export", "nodes_fast": "node_count_fast",
    "nodes_sympy": "node_count_sympy", "promote": "promote_other",
    "train_promote": "train_promote_other", "checkpoint": "checkpoint", "update": "policy_update",
    "rewards": "rewards", "diagnostics": "diagnostics", "analysis": "separability_analysis",
    "polish": "polish_other",
}


def row_of(path: str) -> str:
    parts = path.split("/")
    leaf = parts[-1]
    if parts[0] == "polish":
        return "polish"
    if "inline_polish" in parts:        # 0.13.6 Stage 4
        return "inline_polish"
    if leaf in ("cp_als", "cp_refine", "nodes_fast", "nodes_sympy", "guard", "checkpoint"):
        return _ROWS[leaf]
    # 0.13.6: the child search and the other child fits (the log-root child on
    # all rows, children without search) are separate rows; until 0.13.5 both
    # were ``child_search_lp`` / ``child_search``.
    if "child_search" in parts:
        return "child_search_lp" if leaf == "lp" else "child_search"
    if "child_fit" in parts:
        return "child_fit_lp" if leaf == "lp" else "child_fit"
    if "least_squares" in parts:
        return "fit_least_squares"
    if "start_eval" in parts:
        return "fit_starts"
    return _ROWS.get(leaf, leaf)


def table(seconds: dict, wall: float | None = None) -> dict:
    """Seconds by row of the per-stage table, plus ``other`` (wall minus covered)."""
    rows: Counter = Counter()
    for path, value in seconds.items():
        rows[row_of(path)] += value
    out = {k: round(v, 3) for k, v in sorted(rows.items(), key=lambda kv: -kv[1])}
    if wall is not None:
        out["other"] = round(max(0.0, wall - sum(rows.values())), 3)
        out["wall"] = round(wall, 3)
    return out
