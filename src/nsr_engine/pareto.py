from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

import pandas as pd


_MAXIMIZE_METRICS = frozenset({"r2", "adjusted_r2"})


_T = TypeVar("_T")


def _nondominated(items: list[_T], key: Callable[[_T], tuple[int, float]]) -> list[_T]:
    """Minimize complexity and loss, keeping ties in input order.

    Only the best loss at each complexity can survive. It must strictly
    improve on every simpler model. NaN scores are incomparable, just as
    with pairwise comparisons. Cost is O(n + k log k) for k distinct sizes.
    """
    keys = [key(item) for item in items]
    minima: dict[int, float] = {}
    for size, loss in keys:
        if not math.isnan(loss) and (size not in minima or loss < minima[size]):
            minima[size] = loss

    best = None
    for size in sorted(minima):
        if best is None or minima[size] < best:
            best = minima[size]
        else:
            del minima[size]
    return [
        item for item, (size, loss) in zip(items, keys)
        if math.isnan(loss) or loss == minima.get(size)
    ]


def _fit_metrics(expr: Any, X: pd.DataFrame, y: Any) -> tuple[int, float, float]:
    """Rows scored, RMSE and R2 of ``expr`` on ``(X, y)``.

    Non-finite predictions are dropped rather than poisoning the mean, and the
    row count says how many survived -- an expression defined on a tenth of the
    sample should not read as a good fit.
    """
    import numpy as np

    from nsr_engine._expr import eval_sympy_on

    nan = float("nan")
    try:
        pred = eval_sympy_on(expr, X)
    except Exception:
        return 0, nan, nan
    if pred is None:
        return 0, nan, nan

    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(pred) & np.isfinite(y)
    n = int(mask.sum())
    if n < 2:
        return n, nan, nan

    target = y[mask]
    resid = target - pred[mask]
    rmse = float(math.sqrt(float(np.mean(resid * resid))))
    centered = target - float(np.mean(target))
    ss_tot = float(np.dot(centered, centered))
    ss_res = float(np.dot(resid, resid))
    if ss_tot == 0.0:
        r2 = 1.0 if ss_res == 0.0 else 0.0
    else:
        r2 = 1.0 - ss_res / ss_tot
    return n, rmse, r2


@dataclass
class ParetoPoint:
    equation: str
    sympy_expr: Any
    complexity: int
    mse: float
    score_metric: str = "mse"
    # New in 0.10.0, filled in by fits that use free constants: how many the
    # point has, their fitted values (also written into ``equation``), the
    # engine's ``const_mode``, and the whole fit's constant-fit count and time.
    n_free_consts: int = 0
    theta: tuple[float, ...] | None = None
    const_mode: str = "fixed"
    n_const_fits: int = 0
    const_fit_seconds: float = 0.0
    worst_row: int | None = None
    provenance: dict[str, Any] | None = None

    @property
    def printed(self) -> dict | None:
        """0.13.6: the printed-precision version (``front.print_digits``), or None.

        A dict with ``equation`` (the printed text), ``constants``, ``error``
        (the training error of that text, re-parsed), ``nodes``, ``digits``
        and ``method`` (``"sequential"`` or ``"plain"``). The point's own
        expression and score are the full-precision ones.
        """
        return (self.provenance or {}).get("printed")

    @property
    def score(self) -> float:
        """Accuracy score used for Pareto dominance.

        ``mse`` is retained as the backing field for compatibility with older
        callers. When ``score_metric`` is not ``"mse"``, it contains that
        metric's value.
        """
        if self.score_metric in _MAXIMIZE_METRICS:
            return -self.mse
        return self.mse


class ParetoFront:
    """Collection of (equation, complexity, score) points on a Pareto front.

    Parameters
    ----------
    points:
        The front's points.
    empty_reason:
        New in 0.9.0.  Optional diagnostic explaining *why* a front came back
        empty, quoted by :meth:`elbow` so the caller reads the cause rather
        than a bare "no candidate was accepted".  Producers that know the
        reason -- :class:`~nsr_engine.boosting.ResidualBoostedNSR` records the
        rejection of every round in ``rounds_`` -- pass it here.  Ignored when
        ``points`` is non-empty.
    """

    def __init__(
        self,
        points: list[ParetoPoint],
        *,
        empty_reason: str | None = None,
    ) -> None:
        self.points = points
        self.empty_reason = empty_reason

    def dominance_filter(self) -> ParetoFront:
        """Return a new front keeping only non-dominated points.

        Point A dominates B when A.complexity <= B.complexity AND A.score <= B.score
        with strict inequality in at least one dimension.
        """
        keep = _nondominated(self.points, key=lambda p: (p.complexity, p.score))
        return ParetoFront(keep, empty_reason=self.empty_reason)

    def best(self, max_nodes: int | None = None, *, criterion: str | None = None,
             edge_tolerance: float | None = None, use_printed: bool = False) -> ParetoPoint | None:
        """The point with the best score within ``max_nodes`` (0.13.4).

        When the search ran with ``front.edge_tiebreak``, among the points
        whose score is within the stored relative tolerance of that best
        score, the one with the lowest leave-edge-out score
        (``provenance["edge"]["score"]``) is returned instead; ties are the
        only thing the edge score reorders. ``None`` if no point fits.

        0.13.5: ``criterion`` chooses the rule explicitly (``None`` keeps the
        rule above):

        * ``"error"``: the lowest score (ties: fewer nodes), ignoring edges;
        * ``"edge"``: the lowest edge score among points that have one (ties:
          lower score, then fewer nodes); the lowest score if none has one;
        * ``"error_then_edge"``: among the points whose score is at most
          ``best * (1 + edge_tolerance)``, the lowest edge score (ties: lower
          score, then fewer nodes). ``edge_tolerance`` defaults to the stored
          tolerance, else 0.02. Points without an edge score are not
          candidates; if none within the tolerance has one, the lowest score.

        An edge score that is NaN counts as infinite. The result depends only
        on the points, so it is deterministic.

        0.13.6: ``use_printed=True`` selects on the printed versions
        (``front.print_digits``): among the points whose printed formula has
        at most ``max_nodes`` nodes, the lowest printed error (ties: fewer
        printed nodes). The returned point's ``printed["equation"]``
        reproduces ``printed["error"]`` from its text alone. Raises
        ``ValueError`` if no point has a printed version; ``criterion`` and
        ``edge_tolerance`` must be left at their defaults.
        """
        if use_printed:
            if criterion is not None or edge_tolerance is not None:
                raise ValueError("use_printed selects on printed errors only")
            printed = [p for p in self.points if p.printed is not None]
            if not printed:
                raise ValueError("no point has a printed version (run with front.print_digits)")
            inside = [p for p in printed if max_nodes is None or (
                (p.printed.get("nodes") if p.printed.get("nodes") is not None else p.complexity) <= max_nodes)]
            if not inside:
                return None

            def key(p):
                e = p.printed.get("error")
                e = float("inf") if e is None or e != e else e
                n = p.printed.get("nodes") if p.printed.get("nodes") is not None else p.complexity
                return (e, n, p.score)
            return min(inside, key=key)
        if criterion not in (None, "error", "edge", "error_then_edge"):
            raise ValueError("criterion must be None, 'error', 'edge' or 'error_then_edge'")
        if edge_tolerance is not None and not edge_tolerance >= 0:
            raise ValueError("edge_tolerance must be nonnegative")
        inside = [p for p in self.points if max_nodes is None or p.complexity <= max_nodes]
        if not inside:
            return None
        top = min(inside, key=lambda p: (p.score, p.complexity))
        if criterion == "error":
            return top

        def edge_of(p):
            value = ((p.provenance or {}).get("edge") or {}).get("score")
            return None if value is None else (value if value == value else float("inf"))

        if criterion == "edge":
            scored = [p for p in inside if edge_of(p) is not None]
            return min(scored, key=lambda p: (edge_of(p), p.score, p.complexity)) if scored else top
        edge = (top.provenance or {}).get("edge") or {}
        tolerance = edge.get("tiebreak_tolerance")
        if criterion == "error_then_edge":
            tolerance = edge_tolerance if edge_tolerance is not None else (
                tolerance if tolerance is not None else 0.02)
        elif edge_tolerance is not None and tolerance is not None:
            tolerance = edge_tolerance
        if tolerance is None:
            return top
        limit = top.score + abs(top.score) * tolerance
        tied = [p for p in inside if p.score <= limit and edge_of(p) is not None]
        return min(tied, key=lambda p: (edge_of(p), p.score, p.complexity)) if tied else top

    def elbow(self) -> ParetoPoint:
        """Return the point with the highest score drop per complexity increase.

        Raises
        ------
        ValueError
            If the front is empty.  An empty front is not a degenerate elbow but
            a failed search: no candidate was ever accepted, and there is no
            point to return.  Raising here keeps the failure at its cause
            instead of handing back ``None`` for a caller to trip over one
            attribute access later.  Callers that can legitimately see an empty
            front guard with ``len(front)`` first.
        """
        if not self.points:
            raise ValueError(
                "elbow() on an empty Pareto front; no candidate was accepted"
                + (f" ({self.empty_reason})" if self.empty_reason else "")
            )
        sorted_pts = sorted(self.points, key=lambda p: p.complexity)
        if len(sorted_pts) == 1:
            return sorted_pts[0]

        best_ratio = -math.inf
        best_pt = sorted_pts[-1]
        for i in range(1, len(sorted_pts)):
            delta_score = sorted_pts[i - 1].score - sorted_pts[i].score
            delta_complexity = sorted_pts[i].complexity - sorted_pts[i - 1].complexity
            if delta_complexity > 0 and delta_score > 0:
                ratio = delta_score / delta_complexity
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_pt = sorted_pts[i]
        return best_pt

    def to_frame(self) -> pd.DataFrame:
        metric = self.points[0].score_metric if self.points else "mse"
        return pd.DataFrame(
            [
                {"equation": p.equation, "complexity": p.complexity, metric: p.mse}
                for p in sorted(self.points, key=lambda p: p.complexity)
            ]
        )

    SAVE_COLUMNS = [
        "point",
        "complexity",
        "score_metric",
        "score",
        "is_elbow",
        "fit_rows",
        "fit_rmse",
        "fit_r2",
        "equation",
    ]
    # Appended (new in 0.10.0) only when some point was fitted with free
    # constants, so a default front saves exactly the columns it always did.
    CONST_COLUMNS = [
        "n_free_consts",
        "theta",
        "const_mode",
        "n_const_fits",
        "const_fit_seconds",
    ]

    def save(
        self,
        path: str | Path,
        *,
        X: pd.DataFrame | None = None,
        y: "pd.Series | Any" = None,
    ) -> Path:
        """Write the whole front to ``path`` as CSV and return that path.

        New in 0.9.0.  ``to_frame`` carries the three fields dominance is
        decided on; this carries what a reader needs *afterwards* -- which
        point :meth:`elbow` picks, and, when the data the front was fitted on
        is passed as ``X``/``y``, each point's RMSE and R2 on it.  Those two
        are the familiar scale to compare points on when ``score_metric`` is
        something else, and they are measured from the returned SymPy
        expression, so they describe the formula the caller actually gets.

        ``fit_rmse`` and ``fit_r2`` are in-sample and say nothing about
        generalization: a front is a menu of accuracy/complexity trade-offs,
        and choosing between its points on in-sample error alone picks the
        most complex one every time.  Score the candidates on held-out data
        for that.

        Rows are ordered by complexity, as ``to_frame`` orders them.  Points
        that cannot be evaluated get ``nan`` metrics and ``fit_rows`` of 0
        rather than being dropped -- the file always accounts for the whole
        front.  An empty front writes a header and no rows.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_save_frame(X=X, y=y).to_csv(path, index=False)
        return path

    def to_save_frame(
        self,
        *,
        X: pd.DataFrame | None = None,
        y: "pd.Series | Any" = None,
    ) -> pd.DataFrame:
        """The frame :meth:`save` writes.  New in 0.9.0."""
        import numpy as np

        elbow_eq: str | None = None
        if self.points:
            try:
                elbow_eq = self.elbow().equation
            except Exception:      # a front that cannot pick one is still savable
                elbow_eq = None

        y_arr = None
        if X is not None and y is not None:
            y_arr = np.asarray(y, dtype=np.float64)

        with_consts = any(p.const_mode != "fixed" for p in self.points)
        with_provenance = any(p.provenance is not None for p in self.points)
        rows = []
        for i, p in enumerate(sorted(self.points, key=lambda pt: pt.complexity)):
            fit_rows, fit_rmse, fit_r2 = 0, float("nan"), float("nan")
            if y_arr is not None:
                fit_rows, fit_rmse, fit_r2 = _fit_metrics(p.sympy_expr, X, y_arr)
            rows.append({
                "point": i,
                "complexity": p.complexity,
                "score_metric": p.score_metric,
                "score": p.mse,
                "is_elbow": int(elbow_eq is not None and p.equation == elbow_eq),
                "fit_rows": fit_rows,
                "fit_rmse": fit_rmse,
                "fit_r2": fit_r2,
                "equation": p.equation,
            })
            if with_provenance:
                import json

                rows[-1].update(worst_row=p.worst_row, provenance=json.dumps(p.provenance))
            if with_consts:
                rows[-1].update({
                    "n_free_consts": p.n_free_consts,
                    "theta": (
                        "" if p.theta is None
                        else " ".join(repr(float(t)) for t in p.theta)
                    ),
                    "const_mode": p.const_mode,
                    "n_const_fits": p.n_const_fits,
                    "const_fit_seconds": p.const_fit_seconds,
                })
        columns = self.SAVE_COLUMNS + (self.CONST_COLUMNS if with_consts else [])
        if with_provenance:
            columns += ["worst_row", "provenance"]
        return pd.DataFrame(rows, columns=columns)

    def __len__(self) -> int:
        return len(self.points)

    def __repr__(self) -> str:
        return f"ParetoFront({len(self.points)} points)"
