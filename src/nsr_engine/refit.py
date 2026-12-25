"""Refit and re-export a saved front point with the settings of its search (0.13.4).

A guided search stores, with every returned front point, the record of the
search that produced it (``point.provenance["search"]``): the full
``NeuralDiscoveryConfig`` (as ``to_dict``), its fingerprint, and the engine
settings the fit and the export read. :func:`refit_point` continues fitting a
point's constants from where the search left them, on the rows given, with
the point's own feature and target scales, and exports the result exactly as
the search did (the same ``stable_export``, objective and node cap).

Refitting with settings that differ from the search's can make a point that
exported fine during the search fail to export (for example
``stable_export=False`` where the search used ``True`` gives
``unstable_serialization``). Pass ``config`` only to deliberately change them.
When the export of a refitted point fails, the original point is returned
unchanged, flagged in ``provenance["refit"]``; nothing is raised.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

# Engine settings a search record keeps: everything the constant fit and the
# export read (the policy and its training settings are not needed).
ENGINE_FIELDS = ("score_metric", "const_mode", "error_mode", "error_floor", "max_nodes", "random_state",
                 "binary_ops", "unary_ops", "pow_domain", "const_fit_rows", "search_max_free_consts",
                 "n_random_starts", "const_screen_starts", "discovery_mode", "constant_fit",
                 "const_fit_max_nfev", "standardize", "affine_reward", "boosting", "max_len", "max_depth")


def search_record(engine, config, data_fingerprint, columns) -> dict:
    """The record stored with each front point of a guided search."""
    from nsr_engine import __version__

    settings = {}
    for name in ENGINE_FIELDS:
        value = getattr(engine, name, None)
        settings[name] = list(value) if isinstance(value, tuple) else value
    return dict(version=__version__, config=config.to_dict(), config_fingerprint=config.fingerprint(),
                data_fingerprint=data_fingerprint, columns=list(columns), engine=settings)


def _engine_for(record: dict, config):
    from nsr_engine import NSREngine

    settings = dict(record["engine"])
    for name in ("binary_ops", "unary_ops", "const_screen_starts"):
        if settings.get(name) is not None:
            settings[name] = list(settings[name]) if name != "const_screen_starts" else tuple(settings[name])
    return NSREngine(**settings, neural_config=config, save_front=False, device="cpu")


def refit_point(point, X, y, *, iterations: int = 100, config: Any = None):
    """Continue fitting ``point`` on ``(X, y)`` and export it as its search did.

    ``config`` defaults to the search's stored configuration (recommended);
    a ``NeuralDiscoveryConfig`` or dict replaces it. Returns a new point whose
    ``provenance["refit"]`` records the outcome (``status`` ``"ok"`` or
    ``"export_failed"`` with the ``reason``, the iterations and the error
    before and after). On a failed export the returned point has the
    original's equation, constants and score.
    """
    from nsr_engine.discovery import prepare
    from nsr_engine.freeconst import compile_prefix
    from nsr_engine.guided import _ERRORS, Context, Entry
    from nsr_engine.neural_config import as_config
    from nsr_engine.progressive import FitState, Problem, advance
    from nsr_engine.relative import objective_of

    provenance = point.provenance or {}
    record = provenance.get("search")
    if record is None:
        raise ValueError("this point has no search record (saved before 0.13.4 or not from a guided "
                         "search); refit it with the engine and configuration of its search")
    cfg = as_config(config if config is not None else record["config"])
    engine = _engine_for(record, cfg)
    X, matrix, y, features = prepare(engine, X, y)
    ctx = Context(engine, cfg, X, matrix, y, features)
    # The point's own scales (the search's), not ones derived from these rows.
    scales = provenance.get("x_scale")
    if scales is not None:
        ctx.x_scale = {k: float(scales[k]) for k in features}
        ctx.y_scale = float(scales["target"])
    else:
        ctx.x_scale, ctx.y_scale = {k: 1.0 for k in features}, 1.0
    ctx.arrays = {k: v / ctx.x_scale[k] for k, v in ctx.raw_arrays.items()}
    ctx.y = y / ctx.y_scale
    ctx.objective = objective_of(engine).rescaled(ctx.y_scale)
    key = tuple(provenance["prefix"])
    program = compile_prefix(key, features=features, pow_domain=engine.pow_domain)
    if program is None:
        raise ValueError("the point's tokens do not compile for these features")
    theta = np.asarray(point.theta if point.theta is not None else (), dtype=np.float64)
    problem = ctx.guard(Problem(program, ctx.arrays, ctx.y, stats=ctx.stats, active_rows=engine.const_fit_rows,
                                seed=engine.random_state, objective=ctx.objective))
    before = problem.loss(theta) if program.n_params else None
    state = FitState(theta.copy(), before if before is not None else 0.0, origin="refit")
    if program.n_params and iterations > 0:
        state = advance(problem, state, iterations)
    entry = Entry(key, provenance.get("fingerprint", ""), provenance.get("attempt", 0), program=program,
                  state=state if program.n_params else None,
                  sampled=provenance.get("sampled"))
    outcome = dict(status="ok", iterations=int(state.iterations), loss_before=before,
                   loss_after=float(state.loss) if program.n_params else None,
                   config_fingerprint=cfg.fingerprint(),
                   search_config=cfg.fingerprint() == record.get("config_fingerprint"))
    try:
        new = ctx.point(entry, "refit")
    except _ERRORS as exc:
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        flagged = copy.copy(point)
        flagged.provenance = dict(provenance, refit=dict(outcome, status="export_failed", reason=reason))
        return flagged
    from nsr_engine.guided import _rebuild_expressions

    new = _rebuild_expressions([new])[0]
    new.provenance = dict(new.provenance, search=record, refit=outcome)
    return new
