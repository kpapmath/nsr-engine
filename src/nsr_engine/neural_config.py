"""Typed, opt-in settings for neural discovery beyond 0.11.0.

``NSREngine(neural_config=None)`` (the default) runs the 0.11.0 path
unchanged. Every stage below is off unless its section is enabled, so each
can be switched independently and compared against the baseline.

All budgets are explicit: *iterations* are outer solver steps, which differ
from residual evaluations, Jacobian evaluations and LP solves. The fit
reports each of those separately.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from typing import Any


@dataclass(frozen=True)
class RecorderConfig:
    """Stage 1: record every candidate evaluation before Pareto pruning.

    ``path`` writes JSON lines (one header line, then one line per record).
    ``max_records`` bounds memory and disk use; records past it are counted
    and dropped. No raw observations are stored unless ``store_rows``.
    """

    enabled: bool = False
    path: str | None = None
    max_records: int = 20000
    store_rows: bool = False


@dataclass(frozen=True)
class ProgressiveConfig:
    """Stage 2: budgeted promotion of coefficient fits before pruning.

    ``screen_iterations`` is the cheap stage for every new structure. Each
    entry of ``stage_iterations`` is a later stage that receives a smaller
    subset: ``stage_fractions[k]`` of the valid structures, at least
    ``stage_min[k]``. Stage 0 promotion runs inside every batch before the
    policy update; later stages run once after the search, before the final
    Pareto pruning.
    """

    enabled: bool = False
    screen_iterations: int = 2
    stage_iterations: tuple[int, ...] = (10, 30, 100)
    stage_fractions: tuple[float, ...] = (0.25, 0.10, 0.04)
    stage_min: tuple[int, ...] = (2, 4, 4)
    within_batch: bool = True
    exploration_fraction: float = 0.25
    diverse_fraction: float = 0.25
    size_bands: int = 4
    multistart: int = 2
    least_squares_init: bool = True
    least_squares_nfev: int = 20
    max_solver_evaluations: int | None = None
    max_wall_seconds: float | None = None
    # 0.13.1: share of the wall and work limits kept for the final promotions.
    polish_reserve: float = 0.0
    # 0.13.2: extra screen iterations per free constant (the least-squares
    # proposal grows in proportion), and a stage-2 promotion every this many
    # batches during training (0: none), whose gains feed delayed credit.
    screen_per_constant: float = 0.0
    train_promote_every: int = 0


@dataclass(frozen=True)
class DomainConfig:
    """Stage 3: domain reasoning, data-scaled starts, optional normalization.

    ``generation_masks`` masks a leaf whose completion makes a subtree
    provably invalid on some training row for every parameter value.
    ``prefit_check`` rejects such completed trees before fitting.
    ``scaled_starts`` adds deterministic, data-scaled, domain-compatible
    starts. ``normalize`` rescales features and target by powers of two
    internally and inlines the inverse into the exported expression.
    ``drop_constant_features`` masks columns that are constant on the
    training rows.
    """

    enabled: bool = False
    generation_masks: bool = True
    prefit_check: bool = True
    scaled_starts: bool = True
    normalize: bool = False
    drop_constant_features: bool = True
    # 0.13.1: starts that are finite by construction, and value-parity export.
    safe_starts: bool = False
    stable_export: bool = False


@dataclass(frozen=True)
class ExplorationConfig:
    """Stage 4: diversity metrics, adaptive entropy, novelty and replay.

    The training reward is
    ``-log(eps + E) - lambda * nodes + novelty_weight * novelty`` with
    ``novelty = min(novelty_cap, 1 / sqrt(times the structure was seen))``.
    Novelty and entropy never enter final scoring.
    """

    enabled: bool = False
    window: int = 4
    adaptive_entropy: bool = True
    entropy_min: float = 1e-3
    entropy_max: float = 0.1
    entropy_factor: float = 1.5
    low_novelty: float = 0.3
    high_novelty: float = 0.6
    novelty_weight: float = 0.1
    novelty_cap: float = 1.0
    replay_size: int = 32
    replay_per_band: int = 8
    replay_batch: int = 8
    replay_weight: float = 0.1
    restarts: int = 1
    curriculum: bool = False
    curriculum_start_depth: int = 3
    curriculum_full_probability: float = 0.1


@dataclass(frozen=True)
class ContextConfig:
    """Stage 5: a Deep Sets encoder of the training data conditions the policy."""

    enabled: bool = False
    max_rows: int = 256
    width: int = 32
    feature_tokens: bool = True
    pretrained: str | None = None


@dataclass(frozen=True)
class DecompositionConfig:
    """Stage 6: the controller may split a slot into numerical subproblems.

    ``splits`` are fractions of the remaining token budget given to the first
    child. ``child_fit_nfev`` bounds the auxiliary fit of a first child to
    its provisional target.
    """

    enabled: bool = False
    operators: tuple[str, ...] = ("+", "-", "*", "/")
    splits: tuple[float, ...] = (0.25, 0.5, 0.75)
    child_fit_nfev: int = 12
    max_rows: int = 512


@dataclass(frozen=True)
class SeparationConfig:
    """0.13: learned log root and low-rank separable decomposition.

    ``log_root`` lets the controller model ``ln y`` at the root (the export is
    ``exp(child)``). ``separate`` offers ``SEPARATE(rank, grouping, budget)``
    at slots with a numeric target: the slot becomes
    ``C0 + sum_r C_r * prod_g child_{r,g}``, each child restricted to the
    variables of its group. ``budget_splits`` are the learned choices of the
    fraction of the slot's remaining token room that the children may use,
    shared equally among them (at least one token each). The Stage-1 settings control grid
    detection, the scattered-data surrogate and the CP-ALS that supplies child
    targets; none of them scores a candidate.

    ``oracle`` is for benchmark reference arms only: ``{"rank": R,
    "grouping": [[...], ...]}`` restricts the rank and grouping heads to the
    given choice. It is ``None`` (off) in every normal use.

    0.13.1 (all off by default; with them off 0.13.0 is reproduced token for
    token). ``child_search`` samples ``child_samples`` complete candidates for
    every child slot of an outermost separation from the same controller
    state (clone rows; FORK/JOIN in the trace), fits each to its target
    (``child_search_iterations`` SLP steps, with its outer scale free under
    ``child_projection``) and keeps the lowest loss, ties to fewer tokens.
    ``child_cache_size`` best children per (target, group, room) are kept
    fit-wide and ``child_cache_offer`` of them are offered again as forced
    candidates. ``min_child_room`` (a fraction of ``max_len``) masks ranks,
    groupings and budget splits that cannot give every child that many
    tokens; ``child_budget`` is ``"equal"`` (shared) or ``"greedy"`` (each
    child may use what is left, keeping the minimum for later children).
    ``child_credit_weight`` adds a training-only REINFORCE term per
    candidate child, reward ``-log(1e-12 + loss)``, baseline per (depth,
    group size) with decay ``child_credit_decay``. ``cp_refine_iterations``
    refines a chosen CP decomposition by joint trust-region least squares.
    ``failed_child_fallback`` gives a failed child safe constants and its
    rank term a zero scale; ``resolve_cache`` reuses identical re-solves.
    ``head_entropy_floor`` (nats, weight ``head_entropy_weight``) penalizes
    LOG, SEPARATE, rank, grouping and budget heads whose batch entropy falls
    below it; ``collapse_new_rate`` restarts the heads after
    ``collapse_batches`` batches with fewer new structures than that share.
    ``training_reward`` (``"objective"``, ``"log_ratio"``, ``"smooth"``)
    selects the training-only error; final scoring is unchanged.
    """

    enabled: bool = False
    log_root: bool = True
    separate: bool = True
    max_rank: int = 3
    max_groupings: int = 16
    budget_splits: tuple[float, ...] = (0.25, 0.5, 1.0)
    nested: bool = True
    # Stage-1 analysis
    grid_coverage: float = 0.5
    max_grid_levels: int = 64
    max_cells: int = 20_000
    surrogate_levels: int = 8
    surrogate_folds: int = 5
    surrogate_rows: int = 1500
    table_starts: int = 1
    table_iterations: int = 15
    als_starts: int = 2
    als_iterations: int = 150
    lawson_iterations: int = 4
    # Child targets, child fits and sequential replacement
    resolve_iterations: int = 10
    span_offset: bool = False
    child_fit_iterations: int = 8
    child_loss: str = "absolute"
    analysis_conditioning: bool = True
    aux_reward_weight: float = 0.0
    oracle: dict | None = None
    # 0.13.1 child search: best-of-K children per slot (see docs/separable_discovery.md)
    child_search: bool = False
    child_samples: int = 4
    child_budget: str = "equal"
    min_child_room: float = 0.0
    child_search_iterations: int = 24
    child_projection: bool = True
    child_cache_size: int = 3
    child_cache_offer: int = 1
    child_credit_weight: float = 0.0
    child_credit_decay: float = 0.9
    # 0.13.1 fixes and search health
    failed_child_fallback: bool = False
    resolve_cache: bool = False
    cp_refine_iterations: int = 0
    # 0.13.2 (all off by default)
    node_budget: bool = False
    delayed_credit_weight: float = 0.0
    delayed_credit_decay: float = 0.9
    vp_all: bool = False
    rank_baseline: bool = False
    rank_baseline_decay: float = 0.9
    collapse_cooldown: int = 0
    collapse_per_head: bool = False
    collapse_give_up: int = 0
    child_cache_offer_prob: float = 1.0
    child_cache_no_repeat: bool = False
    log_evidence: bool = False
    # Child quality (0.13.2): selection order among loss / nodes / robust,
    # a relative loss tolerance for ties, rounding digits of "robust", a
    # constant guard (multiple of the input range; 0 = off) and deduplication.
    child_select: tuple = ("loss",)
    child_select_tolerance: float = 0.0
    child_round_digits: int = 3
    child_constant_guard: float = 0.0
    child_dedupe: bool = False
    # cp_refine solver (0.13.2): "dense" (0.13.1, dense Jacobian) or
    # "structured" (Gauss-Newton on the normal equations, no dense Jacobian).
    cp_refine_method: str = "dense"
    # 0.13.3 (throughput): refine new decompositions only in batches whose
    # index is a multiple of this; 1 refines every batch (0.13.2).
    cp_refine_every: int = 1
    head_entropy_floor: float = 0.0
    head_entropy_weight: float = 0.05
    collapse_new_rate: float = 0.0
    collapse_batches: int = 5
    training_reward: str = "objective"
    # 0.13.4 Stage 4 (off: empty). Size-conditioned episodes: every sampled
    # row draws a node budget ``f * max_nodes`` uniformly from these fractions;
    # the node masks use it, the policy sees ``f`` at every decision, and the
    # policy-gradient baselines are kept per level. Needs ``node_budget``.
    size_targets: tuple[float, ...] = ()
    # 0.13.5 Stage 4 (off: 0). Front-aware credit: a new structure's training
    # reward gains this weight times ``max(0, log(b / e))``, its improvement
    # of the archive's best error ``b`` at its own node count or below (the
    # smallest point's error if none is that small). Sampling is unchanged;
    # combines with ``size_targets``. Never part of final scoring.
    front_credit_weight: float = 0.0
    # 0.13.6 Stage 2 (default "current", unchanged): how the sampler projects
    # the exported node count of a tree under construction. "exact" makes the
    # running count exact (a partial export with placeholders) whenever a
    # policy subtree or a separation child is completed, instead of only near a
    # limit, so budgets follow SymPy's flattening and like-term merging.
    node_projection: str = "current"
    # 0.13.6 Stage 5.3 (off: 0). This share of every batch's episodes gets a
    # node budget at the current front's largest gap (largest drop in log
    # error per node between neighbouring front points, at sizes within the
    # caller's caps); needs node_budget.
    gap_targets: float = 0.0


@dataclass(frozen=True)
class RunConfig:
    """0.13.3: long runs that survive and keep their results. All off by default.

    Operational only: none of these changes what the search prefers.
    ``budget_mode="operations"`` changes how the bounded SymPy steps are
    limited (structure and numeric guards instead of a wall clock), which makes
    a run replayable on any machine; it is the only field in the fingerprint.
    ``budget_mode="work"`` (0.13.4) goes further: no wall clock decides
    anything during the search. Exports and node counts are bounded as under
    ``"operations"``; constant fits have no wall deadline; the search stops on
    ``progressive.max_solver_evaluations`` (work units) and the polish reserve
    is a share of that budget only. ``progressive.max_wall_seconds`` is kept
    as an outer safety stop, checked between batches (``stop_reason
    "wall_safety"``), so a run it stops is a prefix of the run without it.
    ``workers`` (0.13.4) fits a batch's candidates in that many processes;
    under ``budget_mode="work"`` the tokens do not depend on it.

    * ``checkpoint_path``: write the front, history, separability report and
      diagnostics to this JSON file, and the resumable state to
      ``checkpoint_path + ".state"``, atomically, every ``checkpoint_every``
      batches and/or every ``checkpoint_minutes`` minutes.
    * ``resume_from``: a ``.state`` file (or its JSON path) of the same
      configuration and data; the run continues from the batch after it.
    * ``max_memory_mb``: stop sampling when the process's resident memory
      exceeds this, polish what exists and return the front normally.
    * ``debug_export_log``: append the tokens of every SymPy export attempt to
      this file before the attempt starts.
    """

    checkpoint_path: str | None = None
    checkpoint_every: int = 0
    checkpoint_minutes: float = 0.0
    resume_from: str | None = None
    max_memory_mb: float | None = None
    debug_export_log: str | None = None
    budget_mode: str = "wall"
    # 0.13.4: processes that fit a batch's candidates (1: in this process).
    workers: int = 1
    # 0.13.5 Stage 1 (off by default): restart on collapse. When the mean
    # new-structure rate of the last ``collapse_window`` batches (since the
    # start or the last restart) is below ``collapse_rate`` and the separation
    # collapse guard, if on, has no reset whose effect is still pending, a
    # fresh policy and generator (seeded from ``random_state`` and the restart
    # count) continue on the remaining budget, at most
    # ``max_collapse_restarts`` times. The archive, front and every cache are
    # kept. There is deliberately no stop on a flat best score.
    restart_on_collapse: bool = False
    collapse_window: int = 50
    collapse_rate: float = 0.02
    max_collapse_restarts: int = 3
    # 0.13.5 Stage 3 (off by default): under ``budget_mode="work"`` with a wall
    # safety limit and no ``max_solver_evaluations``, stop sampling at
    # ``(1 - progressive.polish_reserve)`` of the wall limit and bound the
    # polish by the wall limit, so the run ends within it plus one batch.
    bounded_polish: bool = False
    # 0.13.6 Stage 4 (off: 0). Every ``inline_polish_every`` batches, the
    # archive's best point within each size decile of ``max_nodes`` (and each
    # caller cap of ``size_caps``) gets the final polish's solver and
    # iterations on all fitting rows, while the work spent on this stays
    # within this share of the run's work so far. Past rewards are unchanged;
    # only later comparisons (archive, front, novelty, credit) see the result.
    inline_polish: float = 0.0
    inline_polish_every: int = 25
    # 0.13.6 Stage 5 (off: None). Caller-given node caps, each <= max_nodes,
    # the largest equal to max_nodes. Every episode is sampled under one cap
    # (its node budget, seen by the policy); ``size_cap_shares`` (default:
    # equal) fixes the share of episodes per cap; the policy-gradient
    # comparison set of an episode is the episodes of its own cap.
    size_caps: tuple | None = None
    size_cap_shares: tuple | None = None

    @property
    def any(self) -> bool:
        return self != RunConfig()


@dataclass(frozen=True)
class ThroughputConfig:
    """0.13.4 Stage 1: more search per second. Off by default.

    These change only how constants are fitted during the search, never which
    structures the policy can sample or how a finished point is scored: every
    exported score is still the all-row error.

    * ``fit_rows``: fits during the search (screens, within-batch and
      training-time promotions, start screening) evaluate residuals and
      Jacobians on a fixed subset of this many training rows (always
      containing the rows of the smallest and largest target), instead of on
      all rows. The final promotions (the polish) and every export use all
      rows. ``None``: all rows.
    * ``halving``: successive halving over a batch. Each group of fits (the
      batch's screens, a promotion) first runs this fraction of its
      iterations; the ``halving_keep`` share with the lowest loss (ties by
      order) then runs the rest, and the others stop. 0: off.
    * ``lp_presolve``: HiGHS presolve on the step LPs (``False`` is faster on
      these small LPs; the optimum is the same, a degenerate vertex may differ).
    """

    enabled: bool = False
    fit_rows: int | None = 1500
    halving: float = 0.5
    halving_keep: float = 0.5
    lp_presolve: bool = True
    # 0.13.5 Stage 2 (off by default). ``export_cache``: export results kept by
    # structure and exact constants, so unchanged constants are never
    # re-exported. ``child_halving``: successive halving over the candidates
    # of one child search (``halving`` / ``halving_keep``). ``child_warm_rows``:
    # each child-search LP starts its constraint set from the rows binding at
    # the previous LP of that child (or of the slot's last search), with the
    # same all-row optimum.
    export_cache: bool = False
    export_cache_size: int = 20_000
    child_halving: bool = False
    child_warm_rows: bool = False
    # ``node_oracle``: the fast node count decides sign ties of sums by asking
    # SymPy about that sum alone (``fast_nodes.ORACLE``), instead of sending
    # the whole tree to SymPy; the counts are SymPy's.
    node_oracle: bool = False
    # 0.13.6 Stage 1 (off by default; result-identical when on):
    # ``lp_direct``: the step LPs call HiGHS through scipy's wrapper with the
    # model linprog builds, skipping linprog's input handling (same solution).
    lp_direct: bool = False


@dataclass(frozen=True)
class ExportableConfig:
    """0.13.4 Stage 2: do not fit formulas that cannot be exported. Off by default.

    * ``range_checks``: the export guard's float64 check of every constant-only
      subtree (``export_guard.fold_constants``, the same values export folds)
      is run on every start before fitting, on every line-search trial and
      LS proposal, and on the constants after each fitting round. A start or
      trial the export would refuse counts as invalid, so accepted constants
      stay inside the guard's range; a structure with no start in range is
      refused (``serialization_range`` or ``constant_subtree_nonfinite``)
      before any fit.
    * ``max_invalid_starts``: after this many invalid starts of one start
      family (``default``, ``scaled``, ``safe``, ``shrink``, ...) for a
      structure, its remaining starts of that family are skipped. 0: off.
    """

    enabled: bool = False
    range_checks: bool = True
    max_invalid_starts: int = 3
    # 0.13.6 Stage 3 (both off by default). ``constant_range``: every fitting
    # step (SLP trial, least-squares proposal, start) is also checked against
    # the export's own range test of the numbers SymPy builds (not only the
    # float64 fold), and a step outside it is shortened until it is inside,
    # so the fit returns the best exportable constants instead of a point the
    # export refuses. ``dead_starts``: once every start family of a structure
    # has produced a non-finite start and no start has been finite, its
    # remaining starts are skipped (the structure is refused as before).
    constant_range: bool = False
    dead_starts: bool = False


@dataclass(frozen=True)
class FrontConfig:
    """0.13.4 Stage 4b: checks of the returned formulas. Off by default.

    Both run after the final polish, on the training rows only, and never
    touch sampling, fitting or the training reward: the search's tokens are
    the same with them on or off.

    * ``edge_check``: a leave-edge-out score per front point. For every input
      and each end of its range, the outermost whole levels holding at least
      ``edge_fraction`` of the rows are held out, the point's constants are
      refitted from their search values on the other rows
      (``edge_iterations`` steps of the search's solver), and the held-out
      rows are scored with the search objective. The point's score is the
      largest of these held-out errors (``provenance["edge"]``).
      ``edge_tiebreak``: :meth:`ParetoFront.best` prefers, among the points
      whose error is within a relative ``edge_tolerance`` of the best error
      under the cap, the one with the lowest edge score.
    * ``round_digits``: rounding-robust final constants. Every printed
      constant of a point is rounded to this many significant digits. Also
      tried: the constants rounded, the ones the formula is affine in
      re-solved exactly, ``round_iterations`` refit steps from there, and the
      result rounded again. The better of the two replaces the point when
      its error is within a relative ``round_tolerance`` of the unrounded
      error; otherwise the point is kept unrounded and flagged
      (``provenance["rounding"]``).
    """

    edge_check: bool = False
    edge_fraction: float = 0.05
    edge_iterations: int = 30
    edge_tiebreak: bool = False
    edge_tolerance: float = 0.02
    round_digits: int | None = None
    round_iterations: int = 20
    round_tolerance: float = 0.02
    # 0.13.5 Stage 5: hold out the ``edge_levels`` outermost distinct levels of
    # each input at each end (0: the ``edge_fraction`` rule of 0.13.4).
    edge_levels: int = 0
    # 0.13.5 Stage 6: ``"sequential"`` adds a third rounding candidate: the
    # constants are rounded one at a time (largest magnitude first), every
    # constant not yet rounded is refitted from there (``round_iterations``
    # steps) after each.
    round_method: str = "affine"
    # 0.13.6 Stage 6 (off: None): after the final polish, every returned point
    # also gets a printed version (``point.printed``): constants rounded one
    # at a time to this many significant digits (largest magnitude first), the
    # rest refitted after each (``print_iterations`` steps of the search's
    # solver, all fitting rows); the better of that and plain rounding by
    # training error. The point itself is not changed.
    print_digits: int | None = None
    print_iterations: int = 20


# Run fields that never change the search (left out of the fingerprint).
_OPERATIONAL = ("checkpoint_path", "checkpoint_every", "checkpoint_minutes", "resume_from",
                "max_memory_mb", "debug_export_log", "workers")


_ADDED_0132 = {
    "progressive": ("screen_per_constant", "train_promote_every"),
    "separation": ("node_budget", "delayed_credit_weight", "delayed_credit_decay", "vp_all",
                   "rank_baseline", "rank_baseline_decay", "collapse_cooldown", "collapse_per_head",
                   "collapse_give_up", "child_cache_offer_prob", "child_cache_no_repeat",
                   "log_evidence", "child_select", "child_select_tolerance", "child_round_digits",
                   "child_constant_guard", "child_dedupe", "cp_refine_method"),
}

_ADDED_0133 = {
    "separation": ("cp_refine_every",),
}

_ADDED_0134 = {
    "run": ("workers",),
    "separation": ("size_targets",),
}

_ADDED_0135 = {
    "front": ("edge_levels", "round_method"),
    "separation": ("front_credit_weight",),
    "throughput": ("export_cache", "export_cache_size", "child_halving", "child_warm_rows",
                   "node_oracle"),
    "run": ("restart_on_collapse", "collapse_window", "collapse_rate", "max_collapse_restarts",
            "bounded_polish"),
}

_ADDED_0136 = {
    "front": ("print_digits", "print_iterations"),
    "separation": ("node_projection", "gap_targets"),
    "run": ("inline_polish", "inline_polish_every", "size_caps", "size_cap_shares"),
    "exportable": ("constant_range", "dead_starts"),
    "throughput": ("lp_direct",),
}
_ADDED_0131 = {
    "progressive": ("polish_reserve",),
    "domain": ("safe_starts", "stable_export"),
    "separation": ("child_search", "child_samples", "child_budget", "min_child_room",
                   "child_search_iterations", "child_projection", "child_cache_size",
                   "child_cache_offer", "child_credit_weight", "child_credit_decay",
                   "failed_child_fallback", "resolve_cache", "cp_refine_iterations", "head_entropy_floor", "head_entropy_weight",
                   "collapse_new_rate", "collapse_batches", "training_reward"),
}


@dataclass(frozen=True)
class NeuralDiscoveryConfig:
    recorder: RecorderConfig = field(default_factory=RecorderConfig)
    progressive: ProgressiveConfig = field(default_factory=ProgressiveConfig)
    domain: DomainConfig = field(default_factory=DomainConfig)
    exploration: ExplorationConfig = field(default_factory=ExplorationConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    decomposition: DecompositionConfig = field(default_factory=DecompositionConfig)
    separation: SeparationConfig = field(default_factory=SeparationConfig)
    run: RunConfig = field(default_factory=RunConfig)
    throughput: ThroughputConfig = field(default_factory=ThroughputConfig)
    exportable: ExportableConfig = field(default_factory=ExportableConfig)
    front: FrontConfig = field(default_factory=FrontConfig)

    @property
    def guided(self) -> bool:
        """Whether any stage that changes the search is enabled."""
        return any(getattr(self, name).enabled for name in
                   ("progressive", "domain", "exploration", "context", "decomposition",
                    "separation"))

    def validate(self) -> "NeuralDiscoveryConfig":
        p, e = self.progressive, self.exploration
        c, k = self.context, self.decomposition
        if self.recorder.max_records < 0:
            raise ValueError("recorder.max_records must be nonnegative")
        if (p.screen_iterations < 0 or not p.stage_iterations
                or any(not isinstance(v, int) or v < 1 for v in p.stage_iterations)
                or len(p.stage_fractions) != len(p.stage_iterations)
                or len(p.stage_min) != len(p.stage_iterations)
                or any(not 0 < v <= 1 for v in p.stage_fractions)
                or any(v < 0 for v in p.stage_min)):
            raise ValueError("progressive stages need positive iterations and matching "
                             "fractions in (0, 1] and nonnegative minimums")
        if (not 0 <= p.exploration_fraction <= 1 or not 0 <= p.diverse_fraction <= 1
                or p.exploration_fraction + p.diverse_fraction > 1 or p.size_bands < 1
                or p.multistart < 1 or p.least_squares_nfev < 1):
            raise ValueError("invalid progressive promotion settings")
        if p.max_solver_evaluations is not None and p.max_solver_evaluations < 1:
            raise ValueError("max_solver_evaluations must be positive")
        if p.max_wall_seconds is not None and not p.max_wall_seconds > 0:
            raise ValueError("max_wall_seconds must be positive")
        if not (0 < e.entropy_min <= e.entropy_max and e.entropy_factor > 1
                and 0 <= e.low_novelty < e.high_novelty <= 1 and e.novelty_weight >= 0
                and e.novelty_cap >= 0 and e.replay_size >= 0 and e.replay_batch >= 0
                and e.replay_weight >= 0 and e.restarts >= 1 and e.window >= 1
                and e.curriculum_start_depth >= 1 and e.replay_per_band >= 1
                and 0 <= e.curriculum_full_probability <= 1):
            raise ValueError("invalid exploration settings")
        if c.max_rows < 2 or c.width < 4:
            raise ValueError("context needs max_rows >= 2 and width >= 4")
        if (not set(k.operators) <= {"+", "-", "*", "/"} or not k.operators
                or not k.splits or any(not 0 < s < 1 for s in k.splits)
                or k.child_fit_nfev < 2 or k.max_rows < 2):
            raise ValueError("decomposition needs operators among + - * /, splits in (0, 1)")
        sep = self.separation
        if (sep.max_rank < 1 or sep.max_groupings < 1 or not sep.budget_splits
                or any(not 0 < v <= 1 for v in sep.budget_splits)
                or not 0 < sep.grid_coverage <= 1 or sep.max_grid_levels < 2
                or sep.max_cells < 4 or sep.surrogate_levels < 2 or sep.surrogate_folds < 2
                or sep.surrogate_rows < 10 or sep.als_starts < 1 or sep.als_iterations < 1
                or sep.table_starts < 1 or sep.table_iterations < 1
                or sep.lawson_iterations < 0 or sep.resolve_iterations < 1
                or sep.child_fit_iterations < 1 or sep.aux_reward_weight < 0
                or sep.child_loss not in ("absolute", "exp_relative")
                or not (sep.log_root or sep.separate)
                or sep.child_samples < 1 or sep.cp_refine_iterations < 0 or sep.child_budget not in ("equal", "greedy")
                or not 0 <= sep.min_child_room < 1 or sep.child_search_iterations < 1
                or sep.child_cache_size < 0 or sep.child_cache_offer < 0
                or sep.child_credit_weight < 0 or not 0 <= sep.child_credit_decay < 1
                or sep.head_entropy_floor < 0 or sep.head_entropy_weight < 0
                or not 0 <= sep.collapse_new_rate < 1 or sep.collapse_batches < 1
                or sep.training_reward not in ("objective", "log_ratio", "smooth")
                or sep.delayed_credit_weight < 0 or not 0 <= sep.delayed_credit_decay < 1
                or not 0 <= sep.rank_baseline_decay < 1 or sep.collapse_cooldown < 0
                or sep.collapse_give_up < 0 or not 0 <= sep.child_cache_offer_prob <= 1
                or not sep.child_select or sep.child_select[0] != "loss"
                or any(c not in ("loss", "nodes", "robust") for c in sep.child_select)
                or sep.child_select_tolerance < 0 or sep.child_round_digits < 1
                or sep.child_constant_guard < 0
                or sep.cp_refine_method not in ("dense", "structured") or sep.cp_refine_every < 1):
            raise ValueError("invalid separation settings")
        if p.screen_per_constant < 0 or p.train_promote_every < 0:
            raise ValueError("screen_per_constant and train_promote_every must be nonnegative")
        if not 0 <= p.polish_reserve < 1:
            raise ValueError("progressive.polish_reserve must be in [0, 1)")
        r = self.run
        if (r.checkpoint_every < 0 or r.checkpoint_minutes < 0
                or (r.max_memory_mb is not None and not r.max_memory_mb > 0)
                or r.budget_mode not in ("wall", "operations", "work") or r.workers < 1
                or ((r.checkpoint_every or r.checkpoint_minutes) and not r.checkpoint_path)):
            raise ValueError("invalid run settings: checkpoints need checkpoint_path and a "
                             "nonnegative cadence, max_memory_mb must be positive, budget_mode "
                             "'wall', 'operations' or 'work', workers >= 1")
        if r.collapse_window < 1 or not 0 < r.collapse_rate < 1 or r.max_collapse_restarts < 0:
            raise ValueError("invalid run settings: collapse_window >= 1, collapse_rate in (0, 1), "
                             "max_collapse_restarts >= 0")
        t = self.throughput
        if r.workers > 1 and (not t.enabled or self.recorder.enabled):
            raise ValueError("run.workers > 1 needs throughput.enabled (and no recorder)")
        if sep.front_credit_weight < 0:
            raise ValueError("separation.front_credit_weight must be nonnegative")
        if sep.size_targets and (not sep.node_budget or len(set(sep.size_targets)) != len(sep.size_targets)
                                 or any(not 0 < f <= 1 for f in sep.size_targets)):
            raise ValueError("separation.size_targets needs node_budget and distinct fractions in (0, 1]")
        if (r.inline_polish < 0 or r.inline_polish >= 1 or r.inline_polish_every < 1
                or (r.inline_polish > 0 and not p.enabled)):
            raise ValueError("run.inline_polish must be in [0, 1) (needs progressive), "
                             "inline_polish_every >= 1")
        if r.size_caps is not None:
            caps = tuple(r.size_caps)
            if (not caps or len(set(caps)) != len(caps) or any(int(c) != c or c < 1 for c in caps)
                    or not sep.enabled or not sep.node_budget or sep.size_targets):
                raise ValueError("run.size_caps needs distinct positive integer caps, separation.node_budget "
                                 "and no size_targets")
            if r.size_cap_shares is not None and (
                    len(r.size_cap_shares) != len(caps) or any(not v > 0 for v in r.size_cap_shares)):
                raise ValueError("run.size_cap_shares needs one positive share per cap")
        elif r.size_cap_shares is not None:
            raise ValueError("run.size_cap_shares needs run.size_caps")
        if sep.node_projection not in ("current", "exact"):
            raise ValueError("separation.node_projection must be 'current' or 'exact'")
        if not 0 <= sep.gap_targets < 1 or (sep.gap_targets > 0 and (not sep.node_budget or sep.size_targets)):
            raise ValueError("separation.gap_targets must be in [0, 1), needs node_budget and no size_targets")
        fr = self.front
        if (not 0 < fr.edge_fraction < 0.5 or fr.edge_iterations < 0 or fr.edge_tolerance < 0
                or (fr.round_digits is not None and not 1 <= fr.round_digits <= 15)
                or fr.round_iterations < 0 or fr.round_tolerance < 0
                or (fr.edge_tiebreak and not fr.edge_check) or fr.edge_levels < 0
                or fr.round_method not in ("affine", "sequential")
                or (fr.print_digits is not None and not 1 <= fr.print_digits <= 15)
                or fr.print_iterations < 0):
            raise ValueError("invalid front settings: edge_fraction in (0, 0.5), nonnegative iterations "
                             "and tolerances, round_digits in 1-15 or None, edge_tiebreak needs edge_check")
        if self.exportable.max_invalid_starts < 0:
            raise ValueError("exportable.max_invalid_starts must be nonnegative")
        if t.export_cache_size < 1:
            raise ValueError("throughput.export_cache_size must be positive")
        if ((t.fit_rows is not None and t.fit_rows < 2) or not 0 <= t.halving < 1
                or not 0 < t.halving_keep <= 1):
            raise ValueError("invalid throughput settings: fit_rows >= 2 or None, halving in [0, 1), "
                             "halving_keep in (0, 1]")
        if sep.oracle is not None:
            if (not isinstance(sep.oracle, dict) or set(sep.oracle) != {"rank", "grouping"}
                    or not 1 <= int(sep.oracle["rank"]) <= sep.max_rank
                    or len(sep.oracle["grouping"]) < 2):
                raise ValueError("separation.oracle needs a rank <= max_rank and >= 2 groups")
        for value in asdict(self).values():
            for item in value.values():
                if isinstance(item, float) and not math.isfinite(item):
                    raise ValueError("configuration values must be finite")
        return self

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # A default (off) separation section is omitted, so 0.12 configs keep
        # their dict form and fingerprint.
        if self.separation == SeparationConfig():
            del data["separation"]
        # 0.13.3: the run section is omitted at its default, so earlier configs
        # keep their dict form and fingerprint.
        if self.run == RunConfig():
            del data["run"]
        # 0.13.4: new sections are omitted at their defaults.
        if self.throughput == ThroughputConfig():
            del data["throughput"]
        if self.exportable == ExportableConfig():
            del data["exportable"]
        if self.front == FrontConfig():
            del data["front"]
        # Fields added in 0.13.1 are omitted at their defaults, so earlier
        # configs keep their dict form and fingerprint.
        for section, names in (list(_ADDED_0131.items()) + list(_ADDED_0132.items())
                               + list(_ADDED_0133.items()) + list(_ADDED_0134.items())
                               + list(_ADDED_0135.items()) + list(_ADDED_0136.items())):
            if section not in data:
                continue
            for name in names:
                default = getattr(type(getattr(self, section))(), name)
                if data[section].get(name) == default:
                    del data[section][name]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NeuralDiscoveryConfig":
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown sections {sorted(unknown)}")
        parts = {}
        for f in fields(cls):
            section = f.default_factory()  # type: ignore[misc]
            given = dict(data.get(f.name, {}))
            for key, value in list(given.items()):
                if isinstance(value, list):
                    given[key] = tuple(value)
            parts[f.name] = replace(section, **given)
        return cls(**parts).validate()

    def fingerprint(self) -> str:
        """Hash of the settings that change the search (operational run fields excluded)."""
        data = self.to_dict()
        run = data.pop("run", None)
        if run is not None:
            run = {k: v for k, v in run.items() if k not in _OPERATIONAL and v != getattr(RunConfig(), k)}
            if run:
                data["run"] = run
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def enable(*stages: str, **overrides: Any) -> NeuralDiscoveryConfig:
    """Config with the named sections enabled, e.g. ``enable("progressive", "domain")``.

    ``overrides`` replace fields per section: ``progressive={"multistart": 3}``.
    """
    config = NeuralDiscoveryConfig()
    names = {f.name for f in fields(config)}
    unknown = (set(stages) | set(overrides)) - names
    if unknown:
        raise ValueError(f"unknown sections {sorted(unknown)}")
    parts = {}
    for name in names:
        section = getattr(config, name)
        update = dict(overrides.get(name, {}))
        if name in stages:
            update["enabled"] = True
        parts[name] = replace(section, **update) if update else section
    return NeuralDiscoveryConfig(**parts).validate()


def as_config(value: Any) -> NeuralDiscoveryConfig | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return NeuralDiscoveryConfig.from_dict(value)
    if is_dataclass(value) and isinstance(value, NeuralDiscoveryConfig):
        return value.validate()
    raise TypeError("neural_config must be a NeuralDiscoveryConfig, a dict or None")
