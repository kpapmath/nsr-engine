"""Neural-only discovery on raw observations. All caches live for one fit."""

from __future__ import annotations

import keyword
import math
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch

from nsr_engine._expr import eval_sympy_on, require_sympy
from nsr_engine._neural_policy import PrefixPolicy
from nsr_engine.engine import _time_budget
from nsr_engine.export_guard import counted_timeout as _counted_timeout
from nsr_engine.export_guard import budget as _budget
from nsr_engine.export_guard import log_attempt
from nsr_engine.freeconst import count_params, fit_theta
from nsr_engine.pareto import ParetoFront, ParetoPoint
from nsr_engine.relative import objective_of, signed_relative


def configure(engine):
    if engine.discovery_mode not in ("flat", "hierarchical"):
        raise ValueError("discovery_mode must be flat or hierarchical")
    if engine.standardize or engine.affine_reward or engine.boosting or engine.const_mode != "free":
        raise ValueError("max_abs_relative requires const_mode='free', standardize=False, "
                         "affine_reward=False, boosting=False")
    if (engine.template is not None or engine.evaluator is not None or engine.candidate_filter is not None
            or engine.step_subsample_size is not None or engine.min_len is not None
            or engine.cache_dir is not None or engine.n_jobs != 1 or engine.restarts_per_lambda != 1
            or engine.device_str not in ("cpu", "auto") or engine.diversity_bonus):
        raise ValueError("relative discovery requires single-process CPU fit without templates, "
                         "custom evaluators, filters, subsampling, min_len, disk cache, "
                         "restarts or diversity bonus")
    ops = engine.binary_ops + engine.unary_ops
    if len(set(ops)) != len(ops) or set(ops) & {"arcsin", "arccos", "arctanh", "sigmoid", "cbrt"}:
        raise ValueError("duplicate or unsupported clipped/complex operator in relative discovery")
    if engine.constant_fit is None:
        engine.constant_fit = "custom" if engine.const_optimizer is not None else "relative_slp"
    if engine.constant_fit not in ("relative_slp", "least_squares", "custom"):
        raise ValueError("constant_fit must be relative_slp, least_squares or custom")
    if ((engine.constant_fit == "custom") != (engine.const_optimizer is not None)
            or (engine.const_optimizer is not None and not callable(engine.const_optimizer))):
        raise ValueError("const_optimizer requires constant_fit='custom' or an omitted solver")
    config = getattr(engine, "neural_config", None)
    if config is not None and config.decomposition.enabled and engine.discovery_mode != "hierarchical":
        raise ValueError("numerical decomposition requires discovery_mode='hierarchical'")
    if engine.max_depth is None:
        engine.max_depth = engine.max_len
    if engine.max_nodes is None:
        engine.max_nodes = engine.max_len
    if config is not None and config.separation.enabled:
        _check_separation(engine, config.separation)
    if engine.const_fit_max_nfev is None:
        engine.const_fit_max_nfev = 13
    for name in ("max_len", "max_nodes", "max_depth", "unique_budget", "max_attempts",
                 "batch_size", "n_iters", "hidden_dim", "embed_dim"):
        value = getattr(engine, name)
        if value is not None and (not isinstance(value, int) or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    for name in ("search_max_free_consts", "refine_max_free_consts", "n_random_starts",
                 "const_fit_max_nfev", "refine_max_nfev", "const_fit_rows", "random_state"):
        value = getattr(engine, name)
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if (engine.const_fit_max_nfev < 5 or engine.refine_max_nfev < 5
            or engine.max_len > 256):
        raise ValueError("require max_len <= 256 and fit budgets >= 5")
    if (not engine.lambda_grid or not all(0 <= v and math.isfinite(v) for v in engine.lambda_grid)
            or not 0 < engine.elite_frac <= 1 or not 0 < engine.reward_epsilon <= 1
            or not engine.lr > 0):
        raise ValueError("invalid lambda_grid, elite_frac, reward_epsilon or lr")


def _check_separation(engine, sep):
    """A separated candidate needs room: about max_nodes tokens, 0.35 max_nodes constants."""
    if engine.discovery_mode != "hierarchical":
        raise ValueError("separation requires discovery_mode='hierarchical'")
    if not sep.separate:
        return
    if getattr(sep, "node_budget", False):
        _check_separation_nodes(engine, sep)
        return
    tokens = math.ceil(0.8 * engine.max_nodes)
    consts = math.floor(0.35 * engine.max_nodes)
    problems = []
    if engine.max_len < tokens:
        problems.append(f"max_len={engine.max_len} < {tokens} (0.8 * max_nodes)")
    for name in ("search_max_free_consts", "refine_max_free_consts"):
        if getattr(engine, name) < consts:
            problems.append(f"{name}={getattr(engine, name)} < {consts} (0.35 * max_nodes)")
    if problems:
        raise ValueError("separation with max_nodes=%d cannot reach a full separated tree: %s. "
                         "Raise max_len and the free-constant caps, or lower max_nodes."
                         % (engine.max_nodes, "; ".join(problems)))


def _check_separation_nodes(engine, sep):
    """Node-aware budgets (0.13.2): a full separated tree must fit ``max_nodes``.

    A separation of ``max_rank`` over two groups, every child at its minimum
    room, must fit in ``max_nodes`` exported nodes (skeleton cost measured on
    the export), in ``max_len`` tokens and in the free-constant caps.
    """
    from nsr_engine._guided_policy import _layout_needs
    from nsr_engine.node_cost import layout_node_cost

    rank, groups = sep.max_rank, 2
    n = rank * groups
    min_tokens = max(1, math.ceil(sep.min_child_room * engine.max_len)) if sep.min_child_room else 1
    min_nodes = max(1, math.ceil(sep.min_child_room * engine.max_nodes)) if sep.min_child_room else 1
    fixed, consts, _, _ = _layout_needs(rank, groups)
    need_nodes = layout_node_cost(rank, groups) + n * min_nodes
    need_tokens = fixed + n * min_tokens
    problems = []
    if need_nodes > engine.max_nodes:
        problems.append(f"max_nodes={engine.max_nodes} < {need_nodes} exported nodes")
    if need_tokens > engine.max_len:
        problems.append(f"max_len={engine.max_len} < {need_tokens} tokens")
    for name in ("search_max_free_consts", "refine_max_free_consts"):
        if getattr(engine, name) < consts:
            problems.append(f"{name}={getattr(engine, name)} < {consts}")
    if problems:
        raise ValueError("separation of rank %d over two groups cannot reach a full tree within "
                         "max_nodes=%d: %s. Lower max_rank or min_child_room, or raise the caps."
                         % (rank, engine.max_nodes, "; ".join(problems)))


def node_count(expr, cap):
    """Count occurrences, including repeated subtrees, on the serialized tree."""
    sp = require_sympy()
    count = 0
    for _ in sp.preorder_traversal(expr):
        count += 1
        if count > cap:
            raise ValueError("node_cap")
    return count


_EXPONENT = re.compile(r"[0-9.][eE]([+-]?[0-9]+)")


def check_literals(text):
    """Reject numeric literals outside float64 range before SymPy parses them.

    Exact export can fold fitted constants such as exp(c) into one Float whose
    decimal exponent has billions of digits. Parsing it runs in C code that the
    export time budget cannot interrupt, so it is refused here.
    """
    from nsr_engine.export_guard import refuse

    if len(text) > 32768:
        raise refuse("serialization_length")
    for match in _EXPONENT.finditer(text):
        if abs(int(match.group(1))) > 308:
            raise refuse("serialization_range")


def _export(program, theta, arrays, X, y, cap, objective=None):
    sp = require_sympy()
    pred = program.evaluate(arrays, theta, len(y))
    if pred is None:
        raise ValueError("invalid_domain")
    residual = signed_relative(pred, y, objective)
    # Only generated positional identifiers enter the SymPy parser.
    log_attempt("discovery", getattr(program, "tokens", ()))
    with _counted_timeout(), _budget(2.0):
        expr = program.to_sympy(theta, sp.Symbol, sp, exact=True)
        text = str(expr)
        check_literals(text)
        restored = sp.sympify(text)
        if str(restored) != text:
            raise ValueError("unstable_serialization")
        mapping = {sp.Symbol(k): sp.Symbol(v) for k, v in zip(arrays, X.columns)}
        restored = restored.xreplace(mapping)
        size = node_count(restored, cap)
        exported = eval_sympy_on(restored, X)
        if exported is None:
            raise ValueError("export_domain")
        errors = signed_relative(exported, y, objective)
        if (not np.allclose(pred, exported, rtol=1e-10, atol=0)
                or not np.allclose(residual, errors, rtol=1e-10, atol=1e-12)):
            raise ValueError("serialization_parity")
        return restored, size, float(np.max(np.abs(errors))), int(np.argmax(np.abs(errors)))


def _candidate(engine, key, arrays, X, y, attempt, incumbent=None):
    program = engine._compile(key)
    full = incumbent is not None
    if program is None:
        raise ValueError("invalid_prefix")
    m = program.n_params
    if m > engine.search_max_free_consts or (full and m > engine.refine_max_free_consts):
        raise ValueError("constant_cap")
    stats = engine.const_fit_stats_
    theta = ()
    fit_loss = None
    failures = stats.extra.get("solver_failures", 0)
    if m:
        starts = engine._starts(key, m)
        starts += [np.full(m, c) for c in engine.const_screen_starts]
        if full:
            starts.insert(0, np.array(incumbent.theta))
        start_time = time.perf_counter()
        stats.n_fits += 1
        try:
            fitted, fit_loss, early = fit_theta(
                program, arrays, y, starts=starts, affine=False, objective=engine.score_metric,
                optimizer=engine.const_optimizer, constant_fit=engine.constant_fit,
                max_nfev=engine.refine_max_nfev if full else engine.const_fit_max_nfev,
                n_solve=None if full else 2, active_rows=engine.const_fit_rows,
                seed=engine.random_state, stats=stats, relative_objective=objective_of(engine),
            )
            stats.n_early_exit += int(early)
            theta = tuple(map(float, fitted))
        finally:
            stats.seconds += time.perf_counter() - start_time
    try:
        expr, size, error, worst = _export(program, theta, arrays, X, y, engine.max_nodes,
                                           objective_of(engine))
    except Exception as exc:
        # Keep the fit for the recorder: export can fail after a good fit.
        exc.theta, exc.fit_loss = theta, fit_loss
        raise
    return ParetoPoint(
        equation=str(expr), sympy_expr=expr, complexity=size, mse=error,
        score_metric=engine.score_metric, n_free_consts=m, theta=theta,
        const_mode=engine.const_mode, worst_row=worst,
        provenance=dict(policy=engine.discovery_mode, seed=engine.random_state,
                        trained=engine.train_policy, solver=engine.constant_fit,
                        prefix=key, attempt=attempt, stage="full" if full else "screen",
                        solver_failures=stats.extra.get("solver_failures", 0) - failures),
    )


def _archive(points):
    # One representative per tied pair, with stable insertion-order ties.
    best = math.inf
    front = []
    for point in sorted(points, key=lambda p: (p.complexity, p.score)):
        if point.score < best:
            best = point.score
            front.append(point)
    return front


def _update(engine, policy, optimizer, trace, rewards):
    metrics = {}
    for name, entropy in trace.entropy.items():
        metrics[name + "_entropy"] = float(entropy.mean())
        metrics[name + "_grad_norm"] = 0.0
    values = torch.tensor(rewards, dtype=torch.float64)
    valid = torch.isfinite(values)
    if optimizer is None or not valid.any():
        return metrics
    replay = policy.replay(trace)
    threshold = torch.quantile(values[valid], 1 - engine.elite_frac)
    elite = valid & (values >= threshold)
    advantage = (values[elite] - threshold).detach()
    loss = -(advantage * replay.log_prob[elite]).mean()
    if engine.reinforce_all_valid:
        dense = values[valid]
        advantage = (dense - dense.mean()) / dense.std(unbiased=False).clamp_min(1e-6)
        loss -= (advantage.detach() * replay.log_prob[valid]).mean()
    loss -= engine.entropy_weight * sum(v[valid].mean() for v in replay.entropy.values())
    optimizer.zero_grad()
    loss.backward()
    for name in trace.entropy:
        parameters = list(getattr(policy, name).parameters())
        if name == "decoder" and policy.hierarchical:
            parameters += list(policy.context.parameters())
        norm = torch.nn.utils.clip_grad_norm_(parameters, engine.grad_clip_norm, error_if_nonfinite=True)
        metrics[name + "_grad_norm"] = float(norm)
    optimizer.step()
    return metrics


def prepare(engine, X, y):
    """Validate raw inputs; return (DataFrame, float64 matrix, y, positional names)."""
    y = objective_of(engine).checked(y)
    matrix = np.asarray(X, dtype=np.float64)
    if (matrix.ndim != 2 or len(matrix) != len(y) or not matrix.shape[1]
            or not np.isfinite(matrix).all()):
        raise ValueError("X must be a finite matrix with features and one row per target")
    features = [f"x{i}" for i in range(matrix.shape[1])]
    columns = list(X.columns) if isinstance(X, pd.DataFrame) else features
    if len(set(columns)) != len(columns) or any(
        not isinstance(c, str) or not c.isidentifier() or keyword.iskeyword(c) for c in columns
    ):
        raise ValueError("use unique Python identifiers for feature names or pass a numeric array")
    X = pd.DataFrame(matrix, columns=columns)
    engine._reset_fit_state(features)
    return X, matrix, y, features


def discover(engine, X, y):
    require_sympy()
    config = getattr(engine, "neural_config", None)
    if config is not None and config.guided:
        from nsr_engine.guided import discover_guided

        return discover_guided(engine, X, y, config)
    X, matrix, y, features = prepare(engine, X, y)
    arrays = dict(zip(features, matrix.T))
    recorder = _recorder(engine, config, X, matrix, y, features)
    lib = engine._library(features, torch.device("cpu"))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(engine.random_state)
        policy = PrefixPolicy(lib, engine.embed_dim, engine.hidden_dim,
                              engine.discovery_mode == "hierarchical")
    engine.policy_ = policy
    generator = torch.Generator().manual_seed(engine.random_state)
    optimizer = torch.optim.Adam(policy.parameters(), lr=engine.lr) if engine.train_policy else None
    cache = {}
    invalid = Counter()
    history = []
    attempts = 0
    stats = engine.const_fit_stats_
    stats.extra.update(evaluations=0, lp_calls=0, ls_calls=0, custom_calls=0, solver_failures=0)
    engine.discovery_stats_ = dict(history=history, invalid=invalid)
    for iteration in range(engine.n_iters):
        count = engine.batch_size
        if engine.unique_budget is not None:
            count = min(count, engine.unique_budget - len(cache))
        if engine.max_attempts is not None:
            count = min(count, engine.max_attempts - attempts)
        if not count:
            break
        trace = policy.sample(count, engine.max_len, engine.max_depth,
                              engine.search_max_free_consts, generator)
        engine.last_trace_ = trace
        lam = float(engine.lambda_grid[iteration % len(engine.lambda_grid)])
        rewards = []
        for key in trace.tokens:
            attempts += 1
            if key not in cache:
                if recorder is not None:
                    started, before = time.perf_counter(), dict(stats.extra)
                failure = None
                fit = (None, None)
                try:
                    cache[key] = _candidate(engine, key, arrays, X, y, attempts)
                except (ValueError, ArithmeticError, TimeoutError, RecursionError, TypeError) as exc:
                    failure = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                    invalid[failure] += 1
                    cache[key] = None
                    fit = (getattr(exc, "theta", None), getattr(exc, "fit_loss", None))
                if recorder is not None:
                    _record(recorder, engine, key, attempts, "screen", cache[key], failure,
                            started, before, fit)
            p = cache[key]
            rewards.append(-math.inf if p is None else
                           -math.log(engine.reward_epsilon + p.score) - lam * p.complexity)
        metrics = _update(engine, policy, optimizer, trace, rewards)
        metrics.update(attempts=attempts, unique=len(cache), invalid=dict(invalid), **{"lambda": lam})
        history.append(metrics)
        if engine.on_iteration is not None:
            engine.on_iteration(engine, iteration, metrics.copy())

    points = _archive(p for p in cache.values() if p is not None)
    if engine.refine_constants:
        for p in list(points):
            if not 0 < p.n_free_consts <= engine.refine_max_free_consts or p.score == 0:
                continue
            if recorder is not None:
                started, before = time.perf_counter(), dict(stats.extra)
            try:
                improved = _candidate(engine, p.provenance["prefix"], arrays, X, y,
                                      p.provenance["attempt"], p)
            except (ValueError, ArithmeticError, TimeoutError, RecursionError, TypeError) as exc:
                stats.extra["failed_refits"] = stats.extra.get("failed_refits", 0) + 1
                if recorder is not None:
                    _record(recorder, engine, p.provenance["prefix"], p.provenance["attempt"],
                            "full", None,
                            str(exc) if isinstance(exc, ValueError) else type(exc).__name__,
                            started, before,
                            (getattr(exc, "theta", None), getattr(exc, "fit_loss", None)))
                continue
            if recorder is not None:
                _record(recorder, engine, improved.provenance["prefix"],
                        improved.provenance["attempt"], "full", improved, None,
                        started, before, (None, None))
            # A refit may change the exported size. Keep both tradeoffs.
            if improved.score <= p.score:
                points.append(improved)
    points = _archive(points)
    for p in points:
        p.n_const_fits, p.const_fit_seconds = stats.n_fits, stats.seconds
    engine.discovery_stats_.update(attempts=attempts, unique=len(cache), cache_hits=attempts - len(cache))
    if recorder is not None:
        recorder.close()
        engine.discovery_stats_["recorder"] = recorder.summary()
    reason = None if points else f"no eligible expression in {attempts} attempts: {dict(invalid)}"
    front = ParetoFront(points, empty_reason=reason)
    engine._save_front(front, X, y)
    return front


def _objective_header(engine) -> dict:
    """Recorder header entry for a non-default objective (absent for 0.12 headers)."""
    objective = objective_of(engine)
    return {} if objective.legacy else dict(objective=objective.to_dict())


def _recorder(engine, config, X, matrix, y, features):
    if config is None or not config.recorder.enabled:
        return None
    from nsr_engine._structure import data_fingerprint
    from nsr_engine.recorder import CandidateRecorder

    r = config.recorder
    return CandidateRecorder(
        path=r.path, max_records=r.max_records,
        header=dict(features=features, columns=list(X.columns),
                    data_fingerprint=data_fingerprint(matrix, y), config=config.to_dict(),
                    config_fingerprint=config.fingerprint(), seed=engine.random_state,
                    pow_domain=engine.pow_domain, solver=engine.constant_fit,
                    screen_nfev=engine.const_fit_max_nfev, refine_nfev=engine.refine_max_nfev,
                    starts=list(engine.const_screen_starts), n_random_starts=engine.n_random_starts,
                    **_objective_header(engine)),
        rows=dict(X=matrix, y=y) if r.store_rows else None)


def _record(recorder, engine, key, attempt, stage, point, failure, started, before, fit):
    """Screening record. ``fit`` is (theta, loss) kept from a fit whose export failed;
    ``loss`` is the fitted loss when known, ``exported_loss`` the exported score."""
    extra = engine.const_fit_stats_.extra
    if point is None:
        theta = None if fit[0] is None else list(fit[0])
        loss, exported = fit[1], None
    else:
        theta = list(point.theta)
        loss = exported = point.score
    recorder.record(
        prefix=key, attempt=attempt, stage=stage, theta=theta, loss=loss, exported_loss=exported,
        nodes=None if point is None else point.complexity, failure=failure,
        n_params=count_params(key),
        solver_work={k: extra.get(k, 0) - before.get(k, 0)
                     for k in ("evaluations", "lp_calls", "solver_failures", "invalid_starts")},
        seconds=time.perf_counter() - started, policy_seed=engine.random_state,
    )
