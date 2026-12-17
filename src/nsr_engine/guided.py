"""Guided neural discovery: stages 2-6 of ``NeuralDiscoveryConfig``.

The neural policy is the only source of structures. Solvers fit constants.
Every stage is switched independently; with all of them off this module is
not used and :func:`nsr_engine.discovery.discover` runs the 0.11.0 path.

Rewards are computed once per sample, from the loss known when the sample's
batch is scored (after that batch's own within-batch promotion). Later
promotions never rewrite rewards that were already used.
"""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
import torch

from nsr_engine._expr import eval_sympy_on, require_sympy
from nsr_engine._guided_policy import Environment, GuidedPolicy, merge, subset
from nsr_engine._structure import data_fingerprint, fingerprint, power_of_two, profile, robust_scale
from nsr_engine.discovery import _archive, check_literals, node_count
from nsr_engine.domain import INVALID, analyze
from nsr_engine.engine import _time_budget
from nsr_engine.freeconst import fit_theta
from nsr_engine.pareto import ParetoFront, ParetoPoint
from nsr_engine.progressive import FitState, Problem, advance, scaled_starts, screen
from nsr_engine.relative import signed_relative

_ERRORS = (ValueError, ArithmeticError, TimeoutError, RecursionError, TypeError)
_WORK_KEYS = ("iterations", "residual_evaluations", "jacobian_evaluations", "lp_calls",
              "evaluations", "ls_calls", "solver_failures", "invalid_starts",
              "decomposition_evaluations", "deadline_exits")


@dataclass
class Entry:
    key: tuple
    fingerprint: str
    attempt: int
    program: object = None
    state: FitState | None = None
    point: ParetoPoint | None = None
    reason: str | None = None
    stage: int = -1
    report: dict = field(default_factory=dict)


class Context:
    """Everything one guided fit shares: data, scales, counters, recorder."""

    def __init__(self, engine, config, X_raw, matrix, y, features):
        self.engine, self.config = engine, config
        self.arity = _arity_map(engine)
        self.X_raw, self.y_raw = X_raw, y
        self.features = features
        self.raw_arrays = dict(zip(features, matrix.T))
        self.x_scale = {k: 1.0 for k in features}
        self.y_scale = 1.0
        if config.domain.enabled and config.domain.normalize:
            self.x_scale = {k: power_of_two(robust_scale(v)) for k, v in self.raw_arrays.items()}
            self.y_scale = power_of_two(float(np.median(y)))
        self.arrays = {k: v / self.x_scale[k] for k, v in self.raw_arrays.items()}
        self.y = y / self.y_scale
        self.n = len(y)
        self.stats = engine.const_fit_stats_
        self.data_fp = data_fingerprint(matrix, y)
        self.rejections = {stage: Counter() for stage in ("generation", "prefit", "fit",
                                                          "export", "promotion")}
        self.recovered_starts = 0
        self.started = time.perf_counter()
        p = config.progressive
        self.deadline = (self.started + p.max_wall_seconds
                         if p.enabled and p.max_wall_seconds is not None else None)
        self.recorder = None

    def work(self) -> int:
        extra = self.stats.extra
        return (extra.get("residual_evaluations", 0) + extra.get("jacobian_evaluations", 0)
                + extra.get("decomposition_evaluations", 0))

    def out_of_budget(self) -> bool:
        p = self.config.progressive
        if self.deadline is not None and time.perf_counter() > self.deadline:
            return True
        return (p.enabled and p.max_solver_evaluations is not None
                and self.work() >= p.max_solver_evaluations)

    def record(self, entry: Entry, stage: str, elapsed: float, before: dict, starts=None):
        if self.recorder is None:
            return
        after = self.stats.extra
        self.recorder.record(
            prefix=entry.key, fingerprint=entry.fingerprint, attempt=entry.attempt, stage=stage,
            n_params=getattr(entry.program, "n_params", None),
            starts=None if starts is None else [list(map(float, s)) for s in starts],
            theta=None if entry.state is None else list(map(float, entry.state.theta)),
            loss=None if entry.state is None else entry.state.loss,
            iterations=None if entry.state is None else entry.state.iterations,
            nodes=None if entry.point is None else entry.point.complexity,
            exported_loss=None if entry.point is None else entry.point.score,
            failure=entry.reason, solver_work={k: after.get(k, 0) - before.get(k, 0)
                                               for k in _WORK_KEYS},
            seconds=elapsed, policy_seed=self.engine.random_state,
            origin=None if entry.state is None else entry.state.origin,
        )

    # -- export ----------------------------------------------------------------
    def export(self, program, theta) -> tuple:
        sp = require_sympy()
        pred = program.evaluate(self.arrays, theta, self.n)
        if pred is None:
            raise ValueError("invalid_domain")
        pred = np.broadcast_to(pred, (self.n,)) * self.y_scale
        residual = signed_relative(pred, self.y_raw)

        def leaf(name):
            symbol = sp.Symbol(name)
            scale = self.x_scale.get(name, 1.0)
            return symbol if scale == 1.0 else symbol * sp.nsimplify(1 / scale)

        with _time_budget(2.0):
            expr = program.to_sympy(theta, leaf, sp, exact=True)
            if self.y_scale != 1.0:
                expr = sp.nsimplify(self.y_scale) * expr
            text = str(expr)
            check_literals(text)
            restored = sp.sympify(text)
            if str(restored) != text:
                raise ValueError("unstable_serialization")
            mapping = {sp.Symbol(k): sp.Symbol(v) for k, v in zip(self.features, self.X_raw.columns)}
            restored = restored.xreplace(mapping)
            size = node_count(restored, self.engine.max_nodes)
            exported = eval_sympy_on(restored, self.X_raw)
            if exported is None:
                raise ValueError("export_domain")
            errors = signed_relative(exported, self.y_raw)
            if (not np.allclose(pred, exported, rtol=1e-10, atol=0)
                    or not np.allclose(residual, errors, rtol=1e-10, atol=1e-12)):
                raise ValueError("serialization_parity")
            return restored, size, float(np.max(np.abs(errors))), int(np.argmax(np.abs(errors)))

    def point(self, entry: Entry, stage: str) -> ParetoPoint:
        engine = self.engine
        theta = () if entry.state is None else tuple(map(float, entry.state.theta))
        expr, size, error, worst = self.export(entry.program, theta)
        return ParetoPoint(
            equation=str(expr), sympy_expr=expr, complexity=size, mse=error,
            score_metric=engine.score_metric, n_free_consts=entry.program.n_params, theta=theta,
            const_mode=engine.const_mode, worst_row=worst,
            provenance=dict(policy=engine.discovery_mode, seed=engine.random_state,
                            trained=engine.train_policy, solver=engine.constant_fit,
                            prefix=entry.key, attempt=entry.attempt, stage=stage,
                            fingerprint=entry.fingerprint,
                            iterations=None if entry.state is None else entry.state.iterations,
                            origin=None if entry.state is None else entry.state.origin,
                            x_scale=None if self.y_scale == 1.0 and set(self.x_scale.values()) == {1.0}
                            else dict(self.x_scale, target=self.y_scale)),
        )


def _starts(ctx: Context, key, program, hint):
    engine = ctx.engine
    m = program.n_params
    starts = engine._starts(key, m) + [np.full(m, c) for c in engine.const_screen_starts]
    labels = ["default"] * len(starts)
    if ctx.config.domain.enabled and ctx.config.domain.scaled_starts:
        scaled = scaled_starts(program, ctx.arrays, ctx.y)
        starts += scaled
        labels += ["scaled"] * len(scaled)
    if hint:
        start = np.ones(m)
        for slot, value in hint.items():
            if slot < m:
                start[slot] = value
        starts.append(start)
        labels.append("decomposition")
    return starts, labels


def evaluate_new(ctx: Context, entry: Entry, hint=None) -> None:
    """Compile, check, screen-fit and export one new structure."""
    engine, config = ctx.engine, ctx.config
    if ctx.recorder is not None:
        t0 = time.perf_counter()
        before = ctx.stats.extra.copy()
    starts = None
    try:
        program = engine._compile(entry.key)
        if program is None:
            raise ValueError("invalid_prefix")
        entry.program = program
        m = program.n_params
        if m > engine.search_max_free_consts:
            raise ValueError("constant_cap")
        if config.domain.enabled and config.domain.prefit_check:
            if analyze(entry.key, ctx.arrays, ctx.n, ctx.arity, engine.pow_domain).status == INVALID:
                ctx.rejections["prefit"]["domain_invalid"] += 1
                raise _Rejected("domain_invalid")
        if m:
            starts, labels = _starts(ctx, entry.key, program, hint)
            ctx.stats.n_fits += 1
            fit_start = time.perf_counter()
            try:
                if config.progressive.enabled:
                    p = config.progressive
                    problem = Problem(program, ctx.arrays, ctx.y, stats=ctx.stats,
                                      active_rows=engine.const_fit_rows, seed=engine.random_state)
                    entry.state, entry.report = screen(
                        problem, starts, iterations=p.screen_iterations, multistart=p.multistart,
                        ls_nfev=p.least_squares_nfev if p.least_squares_init else 0,
                        deadline=ctx.deadline, labels=labels)
                    defaults = labels.count("default")
                    if (entry.report["invalid_by_family"].get("default", 0) == defaults
                            and entry.report["winner"] != "default"):
                        ctx.recovered_starts += 1
                else:
                    theta, loss, _ = fit_theta(
                        program, ctx.arrays, ctx.y, starts=starts, affine=False,
                        objective=engine.score_metric, optimizer=engine.const_optimizer,
                        constant_fit=engine.constant_fit, max_nfev=engine.const_fit_max_nfev,
                        n_solve=2, active_rows=engine.const_fit_rows, seed=engine.random_state,
                        stats=ctx.stats)
                    entry.state = FitState(np.asarray(theta, dtype=np.float64), loss, origin="screen")
            except ValueError as exc:
                ctx.rejections["fit"]["no_finite_start" if "starting point" in str(exc)
                                       else "solver_failure"] += 1
                raise _Rejected(str(exc)) from exc
            finally:
                ctx.stats.seconds += time.perf_counter() - fit_start
        else:
            entry.state = None
        entry.stage = 0
        try:
            entry.point = ctx.point(entry, "screen")
        except _ERRORS as exc:
            reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            ctx.rejections["export"][reason] += 1
            raise _Rejected(reason) from exc
    except _Rejected as exc:
        entry.reason = str(exc)
    except _ERRORS as exc:
        entry.reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        ctx.rejections["prefit"][entry.reason] += 1
    if entry.reason is not None:
        entry.point = None
    if ctx.recorder is not None:
        ctx.record(entry, "screen", time.perf_counter() - t0, before, starts)


class _Rejected(Exception):
    pass


def _arity_map(engine) -> dict:
    arity = {op: 2 for op in engine.binary_ops}
    arity.update({op: 1 for op in engine.unary_ops})
    return arity


def promote(ctx: Context, entries: list[Entry], iterations: int, stage: int) -> int:
    """Warm-started extra iterations for each entry. Never loses the incumbent."""
    done = 0
    for entry in entries:
        if ctx.out_of_budget():
            ctx.rejections["promotion"]["budget"] += 1
            break
        t0 = time.perf_counter()
        if ctx.recorder is not None:
            before = ctx.stats.extra.copy()
        problem = Problem(entry.program, ctx.arrays, ctx.y, stats=ctx.stats,
                          active_rows=ctx.engine.const_fit_rows, seed=ctx.engine.random_state)
        new = advance(problem, entry.state, iterations, ctx.deadline)
        ctx.stats.seconds += time.perf_counter() - t0
        if new.loss < entry.state.loss:
            old_state, old_point = entry.state, entry.point
            entry.state = new
            try:
                entry.point = ctx.point(entry, f"promotion{stage}")
            except _ERRORS as exc:
                reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                ctx.rejections["promotion"][reason] += 1
                entry.state, entry.point = old_state, old_point
        else:
            entry.state = new  # records iterations spent and convergence
        entry.stage = max(entry.stage, stage)
        done += 1
        if ctx.recorder is not None:
            ctx.record(entry, f"promotion{stage}", time.perf_counter() - t0, before)
    return done


def choose(entries: list[Entry], count: int, config, rng: np.random.Generator) -> list[Entry]:
    """Mixture of low-error, size-band-diverse and random candidates."""
    pool = [e for e in entries if e.point is not None and e.state is not None
            and not e.state.converged and e.program.n_params]
    if count <= 0 or not pool:
        return []
    count = min(count, len(pool))
    p = config.progressive
    n_random = int(round(count * p.exploration_fraction))
    n_diverse = int(round(count * p.diverse_fraction))
    n_low = max(0, count - n_random - n_diverse)
    ranked = sorted(pool, key=lambda e: (e.point.score, e.point.complexity, e.key))
    chosen = ranked[:n_low]
    rest = ranked[n_low:]
    if rest and n_diverse:
        sizes = np.array([e.point.complexity for e in rest])
        edges = np.unique(np.quantile(sizes, np.linspace(0, 1, p.size_bands + 1)))
        bands = np.clip(np.searchsorted(edges, sizes, side="right") - 1, 0, max(len(edges) - 2, 0))
        by_band = {b: [e for e, k in zip(rest, bands) if k == b] for b in sorted(set(bands))}
        seen_fp = {e.fingerprint for e in chosen}
        while n_diverse and any(by_band.values()):
            for band in list(by_band):
                items = [e for e in by_band[band] if e.fingerprint not in seen_fp]
                by_band[band] = items
                if items and n_diverse:
                    pick = items.pop(0)
                    chosen.append(pick)
                    seen_fp.add(pick.fingerprint)
                    n_diverse -= 1
        chosen_keys = {e.key for e in chosen}
        rest = [e for e in rest if e.key not in chosen_keys]
    n_random += n_diverse  # unused diversity slots become exploration
    if rest and n_random:
        picks = rng.choice(len(rest), min(n_random, len(rest)), replace=False)
        chosen += [rest[i] for i in sorted(picks)]
    return chosen


def _stage_count(n_valid: int, fraction: float, minimum: int) -> int:
    return max(minimum, int(math.ceil(fraction * n_valid)))


class ReplayBuffer:
    """Diverse elites: one per structure, at most ``per_band`` per size band."""

    def __init__(self, size: int, per_band: int):
        self.size, self.per_band = size, per_band
        self.items: dict[str, tuple] = {}

    def offer(self, fp: str, reward: float, band: int, trace) -> None:
        if not self.size or not math.isfinite(reward):
            return
        if fp in self.items and self.items[fp][0] >= reward:
            return
        self.items[fp] = (reward, band, trace)
        in_band = sorted((k for k, v in self.items.items() if v[1] == band),
                         key=lambda k: -self.items[k][0])
        for k in in_band[self.per_band:]:
            del self.items[k]
        if len(self.items) > self.size:
            worst = min(self.items, key=lambda k: self.items[k][0])
            del self.items[worst]

    def sample(self, count: int, rng: np.random.Generator):
        keys = sorted(self.items)
        if not keys or not count:
            return None
        picks = rng.choice(len(keys), min(count, len(keys)), replace=False)
        return merge([self.items[keys[i]][2] for i in sorted(picks)])


def _update(engine, policy, optimizer, trace, rewards, entropy_weight, replay_trace, replay_weight):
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
    loss -= entropy_weight * sum(v[valid].mean() for v in replay.entropy.values())
    if replay_trace is not None and replay_weight > 0:
        imitation = -policy.replay(replay_trace).log_prob.mean()
        metrics["imitation_loss"] = float(imitation)
        loss = loss + replay_weight * imitation
    optimizer.zero_grad()
    loss.backward()
    groups = {name: list(getattr(policy, name).parameters()) for name in trace.entropy}
    if policy.hierarchical:
        groups["decoder"] += list(policy.context.parameters())
    if policy.encoder is not None:
        groups["encoder"] = list(policy.encoder.parameters())
    for name, parameters in groups.items():
        parameters = [p for p in parameters if p.grad is not None]
        if not parameters:
            metrics[name + "_grad_norm"] = 0.0
            continue
        norm = torch.nn.utils.clip_grad_norm_(parameters, engine.grad_clip_norm,
                                              error_if_nonfinite=True)
        metrics[name + "_grad_norm"] = float(norm)
    rest = [p for p in policy.parameters() if p.grad is not None
            and not any(p is q for ps in groups.values() for q in ps)]
    if rest:
        torch.nn.utils.clip_grad_norm_(rest, engine.grad_clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return metrics


def _entropy_bits(tokens, operators) -> float:
    counts = Counter(t for seq in tokens for t in seq if t in operators)
    total = sum(counts.values())
    if not total:
        return 0.0
    return float(-sum(c / total * math.log2(c / total) for c in counts.values()))


def build_policy(engine, config, lib, features, matrix, y, seed):
    from nsr_engine.dataset_encoder import summarize

    c, k = config.context, config.decomposition
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        policy = GuidedPolicy(
            lib, engine.embed_dim, engine.hidden_dim, engine.discovery_mode == "hierarchical",
            context_width=c.width if c.enabled else None, n_features=len(features),
            feature_tokens=c.feature_tokens, decomposition=k if k.enabled else None,
            binary_ops=engine.binary_ops)
    if c.enabled:
        policy.summary = summarize(matrix, y, max_rows=c.max_rows, seed=engine.random_state)
        if c.pretrained:
            from nsr_engine.pretrain import load_into

            load_into(policy, c.pretrained)
    return policy


def discover_guided(engine, X, y, config):
    require_sympy()
    from nsr_engine.discovery import prepare
    from nsr_engine.recorder import CandidateRecorder

    X, matrix, y, features = prepare(engine, X, y)
    ctx = Context(engine, config, X, matrix, y, features)
    lib = engine._library(features, torch.device("cpu"))
    prof = profile(ctx.raw_arrays, y)
    if config.recorder.enabled:
        ctx.recorder = CandidateRecorder(
            path=config.recorder.path, max_records=config.recorder.max_records,
            header=dict(features=features, columns=list(X.columns), data_fingerprint=ctx.data_fp,
                        config=config.to_dict(), config_fingerprint=config.fingerprint(),
                        seed=engine.random_state, pow_domain=engine.pow_domain,
                        scales=dict(ctx.x_scale, target=ctx.y_scale)),
            rows=dict(X=matrix, y=y) if config.recorder.store_rows else None)
    d, e = config.domain, config.exploration
    v_out = len(lib.vocab) - 1
    forbidden = None
    if d.enabled and d.drop_constant_features:
        const = {k for k, v in prof["features"].items() if v["constant"]}
        if const and len(const) < len(features):
            forbidden = [lib.vocab[i] in const for i in range(v_out)]
    fit_matrix = None
    if config.context.enabled or config.decomposition.enabled:
        fit_matrix = np.column_stack([ctx.arrays[k] for k in features])
    z = None
    if config.decomposition.enabled:
        med = np.median(fit_matrix, 0)
        scale = np.array([robust_scale(c) for c in fit_matrix.T])
        z = np.arcsinh((fit_matrix - med) / scale)
    cache: dict[tuple, Entry] = {}
    seen_fp: Counter = Counter()
    history, attempts = [], 0
    stats = ctx.stats
    stats.extra.update({k: 0 for k in _WORK_KEYS})
    rng = np.random.default_rng(engine.random_state)
    operators = set(engine.binary_ops) | set(engine.unary_ops)
    engine.discovery_stats_ = dict(history=history, invalid=Counter())
    restarts = e.restarts if e.enabled else 1
    iteration = 0
    stop = False
    for restart in range(restarts):
        if stop:
            break
        seed = engine.random_state + 7919 * restart
        policy = build_policy(engine, config, lib, features, fit_matrix, ctx.y, seed)
        engine.policy_ = policy
        generator = torch.Generator().manual_seed(seed)
        optimizer = torch.optim.Adam(policy.parameters(), lr=engine.lr) if engine.train_policy else None
        buffer = ReplayBuffer(e.replay_size if e.enabled else 0, e.replay_per_band)
        entropy_weight = (min(max(engine.entropy_weight, e.entropy_min), e.entropy_max)
                          if e.enabled and e.adaptive_entropy else engine.entropy_weight)
        rolling = deque(maxlen=e.window)
        share = (restart + 1) / restarts
        iterations_here = engine.n_iters // restarts + (restart < engine.n_iters % restarts)
        for local in range(iterations_here):
            count = engine.batch_size
            if engine.unique_budget is not None:
                count = min(count, math.ceil(engine.unique_budget * share) - len(cache))
            if engine.max_attempts is not None:
                count = min(count, math.ceil(engine.max_attempts * share) - attempts)
            if count <= 0 or ctx.out_of_budget():
                stop = ctx.out_of_budget()
                break
            env = Environment(ctx.arrays, ctx.n, ctx.arity, engine.pow_domain,
                              domain_masks=d.enabled and d.generation_masks,
                              feature_forbidden=forbidden,
                              y=ctx.y if config.decomposition.enabled else None, z=z,
                              decomposition=config.decomposition, stats=stats)
            if e.enabled and e.curriculum:
                progress = local / max(1, iterations_here - 1)
                depth = round(e.curriculum_start_depth
                              + (engine.max_depth - e.curriculum_start_depth) * progress)
                full = rng.random(count) < e.curriculum_full_probability
                env.depth_limits = [engine.max_depth if f else min(engine.max_depth, max(1, depth))
                                    for f in full]
            trace = policy.sample(count, engine.max_len, engine.max_depth,
                                  engine.search_max_free_consts, generator, env)
            engine.last_trace_ = trace
            lam = float(engine.lambda_grid[iteration % len(engine.lambda_grid)])
            for info in env.infos:
                ctx.rejections["generation"]["domain_masked_leaves"] += info.domain_masked
                ctx.rejections["generation"]["domain_unavoidable"] += info.domain_unavoidable
            fresh = []
            fps = []
            for i, key in enumerate(trace.tokens):
                attempts += 1
                if key not in cache:
                    entry = Entry(key, fingerprint(key, ctx.arity), attempts)
                    cache[key] = entry
                    evaluate_new(ctx, entry, env.infos[i].theta_hints if env.infos else None)
                    if entry.reason is not None:
                        engine.discovery_stats_["invalid"][entry.reason] += 1
                    fresh.append(entry)
                fps.append(cache[key].fingerprint)
            p = config.progressive
            if p.enabled and p.within_batch:
                valid = [x for x in fresh if x.point is not None]
                chosen = choose(valid, _stage_count(len(valid), p.stage_fractions[0], p.stage_min[0])
                                if valid else 0, config, rng)
                promote(ctx, chosen, p.stage_iterations[0], 1)
            rewards, base_rewards, novelty = [], [], []
            previous_structures = len(seen_fp)
            for key, fp in zip(trace.tokens, fps):
                entry = cache[key]
                seen_fp[fp] += 1
                if entry.point is None:
                    rewards.append(-math.inf)
                    base_rewards.append(-math.inf)
                    novelty.append(0.0)
                    continue
                base = -math.log(engine.reward_epsilon + entry.point.score) - lam * entry.point.complexity
                bonus = min(e.novelty_cap, 1 / math.sqrt(seen_fp[fp])) if e.enabled else 0.0
                base_rewards.append(base)
                novelty.append(bonus)
                rewards.append(base + (e.novelty_weight * bonus if e.enabled else 0.0))
            replay_trace = None
            if e.enabled and buffer.size and e.replay_batch:
                replay_trace = buffer.sample(e.replay_batch, rng)
            metrics = _update(engine, policy, optimizer, trace, rewards, entropy_weight,
                              replay_trace, e.replay_weight if e.enabled else 0.0)
            if e.enabled and buffer.size:
                band_width = max(1, engine.max_nodes // 4)
                for i, (key, fp, r) in enumerate(zip(trace.tokens, fps, base_rewards)):
                    if math.isfinite(r):
                        buffer.offer(fp, r, cache[key].point.complexity // band_width,
                                     subset(trace, [i]))
            # Diversity and collapse diagnostics.
            n = len(trace.tokens)
            new_structures = len(seen_fp) - previous_structures
            controller = [dd for dd in trace.decisions if dd.controller]
            ctrl_actions = torch.cat([dd.action for dd in controller]) if controller else torch.zeros(0)
            sizes = [len(t) for t in trace.tokens]
            metrics.update(
                attempts=attempts, unique=len(cache), restart=restart, **{"lambda": lam},
                distinct_prefix_rate=len(set(trace.tokens)) / n,
                new_prefix_rate=len(fresh) / n,
                distinct_structure_rate=len(set(fps)) / n,
                new_structure_rate=new_structures / n,
                valid_fraction=sum(1 for r in rewards if math.isfinite(r)) / n,
                operator_entropy_bits=_entropy_bits(trace.tokens, operators),
                delegation_frequency=float((ctrl_actions == policy.defer).float().mean())
                if len(ctrl_actions) else 0.0,
                decomposition_frequency=float((ctrl_actions > policy.defer).float().mean())
                if len(ctrl_actions) else 0.0,
                size_mean=float(np.mean(sizes)), size_max=int(max(sizes)),
                size_quartiles=[float(q) for q in np.quantile(sizes, [.25, .5, .75])],
                entropy_weight=entropy_weight, novelty_mean=float(np.mean(novelty)),
                replay_size=len(buffer.items), solver_work=ctx.work(),
                seconds=time.perf_counter() - ctx.started,
                invalid=dict(engine.discovery_stats_["invalid"]),
            )
            if e.enabled and e.adaptive_entropy:
                rolling.append(metrics["new_structure_rate"])
                mean = float(np.mean(rolling))
                if mean < e.low_novelty:
                    entropy_weight = min(e.entropy_max, entropy_weight * e.entropy_factor)
                elif mean > e.high_novelty:
                    entropy_weight = max(e.entropy_min, entropy_weight / e.entropy_factor)
                metrics["rolling_new_structure_rate"] = mean
            history.append(metrics)
            if engine.on_iteration is not None:
                engine.on_iteration(engine, iteration, metrics.copy())
            iteration += 1

    entries = list(cache.values())
    p = config.progressive
    if p.enabled:
        first = 1 if p.within_batch else 0
        for k in range(first, len(p.stage_iterations)):
            valid = [x for x in entries if x.point is not None]
            chosen = choose(valid, _stage_count(len(valid), p.stage_fractions[k], p.stage_min[k]),
                            config, rng)
            promote(ctx, chosen, p.stage_iterations[k], k + 1)
    points = _archive(x.point for x in entries if x.point is not None)
    if not p.enabled and engine.refine_constants:
        points = _baseline_refine(ctx, cache, points)
    for point in points:
        point.n_const_fits, point.const_fit_seconds = stats.n_fits, stats.seconds
    if ctx.recorder is not None:
        ctx.recorder.close()
    valid = sum(1 for x in entries if x.point is not None)
    engine.discovery_stats_.update(
        attempts=attempts, unique=len(cache), cache_hits=attempts - len(cache),
        unique_structures=len({x.fingerprint for x in entries}), valid_unique=valid,
        rejections={k: dict(v) for k, v in ctx.rejections.items()},
        recovered_starts=ctx.recovered_starts, profile=prof,
        recorder=None if ctx.recorder is None else ctx.recorder.summary(),
    )
    engine.discovery_report_ = dict(
        config=config.to_dict(), config_fingerprint=config.fingerprint(),
        data_fingerprint=ctx.data_fp, wall_seconds=time.perf_counter() - ctx.started,
        budgets=dict(max_attempts=engine.max_attempts, unique_budget=engine.unique_budget,
                     n_iters=engine.n_iters, max_solver_evaluations=p.max_solver_evaluations,
                     max_wall_seconds=p.max_wall_seconds),
        actual=dict(attempts=attempts, unique=len(cache), valid_unique=valid, batches=len(history),
                    fits=stats.n_fits, solver_seconds=stats.seconds,
                    work={k: stats.extra.get(k, 0) for k in _WORK_KEYS}, solver_work=ctx.work()),
        stages=Counter(x.stage for x in entries if x.point is not None),
    )
    reason = None
    if not points:
        reason = (f"no eligible expression in {attempts} attempts within max_nodes="
                  f"{engine.max_nodes}: {dict(engine.discovery_stats_['invalid'])}")
    front = ParetoFront(points, empty_reason=reason)
    engine._save_front(front, X, y)
    return front


def _baseline_refine(ctx: Context, cache, points):
    """0.11.0 archive refit: more evaluations for archive members only."""
    engine = ctx.engine
    out = list(points)
    for p in points:
        if not 0 < p.n_free_consts <= engine.refine_max_free_consts or p.score == 0:
            continue
        entry = cache[p.provenance["prefix"]]
        starts, _ = _starts(ctx, entry.key, entry.program, None)
        starts.insert(0, np.array(p.theta))
        t0 = time.perf_counter()
        try:
            theta, _, _ = fit_theta(
                entry.program, ctx.arrays, ctx.y, starts=starts, affine=False,
                objective=engine.score_metric, optimizer=engine.const_optimizer,
                constant_fit=engine.constant_fit, max_nfev=engine.refine_max_nfev,
                n_solve=None, active_rows=engine.const_fit_rows, seed=engine.random_state,
                stats=ctx.stats)
            refit = Entry(entry.key, entry.fingerprint, entry.attempt, entry.program,
                          FitState(np.asarray(theta), 0.0, origin="refine"))
            improved = ctx.point(refit, "full")
        except _ERRORS:
            ctx.stats.extra["failed_refits"] = ctx.stats.extra.get("failed_refits", 0) + 1
            continue
        finally:
            ctx.stats.seconds += time.perf_counter() - t0
            ctx.stats.n_fits += 1
        if improved.score <= p.score:
            out.append(improved)
    return _archive(out)
