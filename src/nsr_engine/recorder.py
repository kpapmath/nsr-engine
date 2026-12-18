"""Bounded candidate recorder and deterministic replay (stage 1).

The recorder sees every candidate evaluation *before* Pareto pruning, so a
structure that was later discarded can be refitted with a larger budget.
Records hold the complete prefix, feature ordering, constant slots, starts,
fitted parameters, seeds, losses, solver work, failure reason and timing,
plus fingerprints of the fitting data and configuration. Raw observations
are stored only with ``store_rows=True``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from nsr_engine.freeconst import FREE_CONST_TOKEN, PARAM_UNARY_OPS, compile_prefix

FORMAT = "nsr-candidates/1"


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else repr(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


class CandidateRecorder:
    def __init__(self, *, path: str | Path | None = None, max_records: int = 20000,
                 header: Mapping[str, Any] | None = None, rows: Mapping[str, Any] | None = None):
        self.path = Path(path) if path is not None else None
        self.max_records = max_records
        self.records: list[dict] = []
        self.dropped = 0
        self.header = dict(format=FORMAT, created=time.time(), **(header or {}))
        if rows is not None:
            self.header["rows"] = _plain(rows)
        self._handle = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("w", buffering=1)  # line-buffered: survives interrupts
            self._handle.write(json.dumps(_plain(self.header), allow_nan=False) + "\n")

    def record(self, **fields: Any) -> None:
        if len(self.records) >= self.max_records:
            self.dropped += 1
            return
        prefix = tuple(fields.get("prefix", ()))
        fields.setdefault("slots", [i for i, t in enumerate(prefix)
                                    if t == FREE_CONST_TOKEN or t in PARAM_UNARY_OPS])
        entry = _plain(fields)
        self.records.append(entry)
        if self._handle is not None:
            self._handle.write(json.dumps(entry, allow_nan=False) + "\n")

    def close(self) -> None:
        if self._handle is not None:
            self._handle.write(json.dumps(dict(end=True, records=len(self.records),
                                               dropped=self.dropped)) + "\n")
            self._handle.close()
            self._handle = None

    def summary(self) -> dict:
        return dict(records=len(self.records), dropped=self.dropped,
                    path=None if self.path is None else str(self.path))


def load(path: str | Path) -> tuple[dict, list[dict]]:
    lines = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not lines or lines[0].get("format") != FORMAT:
        raise ValueError("not a candidate record file")
    return lines[0], [r for r in lines[1:] if not r.get("end")]


def replay(records: Iterable[Mapping[str, Any]], X, y, *, header: Mapping[str, Any],
           pow_domain: str | None = None) -> list[dict]:
    """Re-evaluate recorded parameters on matching data, deterministically.

    Raises if the data fingerprint differs: replay never silently runs on
    other rows. Returns, per record with fitted parameters, the recorded and
    recomputed losses.
    """
    from nsr_engine._structure import data_fingerprint
    from nsr_engine.relative import Objective

    matrix = np.asarray(X, dtype=np.float64)
    objective = Objective(**header.get("objective", {}))
    y = objective.checked(y)
    d = objective.scale(y)
    if data_fingerprint(matrix, y) != header.get("data_fingerprint"):
        raise ValueError("data fingerprint does not match the recording")
    features = list(header["features"])
    if pow_domain is None:
        pow_domain = header.get("pow_domain", "abs")
    arrays = dict(zip(features, matrix.T))
    out = []
    for record in records:
        theta = record.get("theta")
        if theta is None or record.get("failure"):
            continue
        program = compile_prefix(record["prefix"], features=features, pow_domain=pow_domain)
        with np.errstate(all="ignore"):
            pred = program.evaluate(arrays, np.asarray(theta, dtype=np.float64), len(y))
            loss = (float(np.max(np.abs(pred / d - y / d))) if pred is not None
                    else float("inf"))
        out.append(dict(prefix=record["prefix"], stage=record.get("stage"),
                        recorded=record.get("loss"), replayed=loss))
    return out
