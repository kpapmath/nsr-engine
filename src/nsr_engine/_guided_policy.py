"""PrefixPolicy with optional dataset context, domain masks, per-sample depth
limits, learned numerical decomposition and learned separable decomposition.

With every option off it samples exactly what :class:`PrefixPolicy` samples
(same parameters, same random stream, same masks), which the tests check.
With separation off it samples exactly what 0.12.0 sampled.

Decomposition (0.12): at a controller slot whose target ``t`` is defined (the
root, with ``t = y``, or the second child of an earlier decomposition) the
controller may pick ``DECOMPOSE(op, split)``. The operator becomes a tree
node; the first child gets ``split`` of the remaining token budget. When the
first child ``g`` is complete, its constants are fitted to ``t`` with a
stable auxiliary loss, and the second child's provisional target is derived:
``t - g`` (``+``), ``g - t`` (``-``), ``t / g`` (``*``, only if ``g`` is
safely nonzero) or ``g / t`` (``/``, only offered if ``t`` is safely
nonzero). Summaries of that target condition every decision in the second
child. Targets may be zero or negative; they never reach the
positive-target relative solver. Credit always comes from the joint fit of
the complete expression against the original ``y``.

Separation (0.13): ``LOG`` at the root models ``ln y`` (the tree is
``exp(child)``; the child's target is ``ln y``). ``SEPARATE`` at a slot with
a target on a product grid is followed by three head decisions -- rank
``R``, a grouping of the slot's variables into at least two groups, and a
budget split -- and the slot becomes ``C0 + sum_r C_r * prod_g child_{r,g}``.
Child ``(r, g)`` may only use the variables of group ``g``. Children are
completed in prefix order; before each child starts, the completed ones are
fitted to their targets and the CP factors are re-solved with those
children span-constrained, so later targets absorb earlier errors. Every
decision and mask is stored in the trace, so replay is exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from nsr_engine._neural_policy import Decision, PrefixPolicy, Trace
from nsr_engine.dataset_encoder import DatasetEncoder, Summary
from nsr_engine.domain import Builder
from nsr_engine.freeconst import compile_prefix, count_params

N_COND = 10
DECODER, CONTROLLER, RANK, GROUPING, SPLIT, EMIT = 0, 1, 2, 3, 4, -1
FORK, JOIN = 5, 6   # child search (0.13.1): copy rows into clones / a clone back
HEAD_NAMES = {RANK: "rank", GROUPING: "grouping", SPLIT: "budget"}
N_RANK_AUX = 2      # per-rank error feature and validity are added per rank
N_GROUP_AUX = 3     # error feature, validity, groups / variables


@dataclass
class GuidedDecision(Decision):
    cond: torch.Tensor | None = None          # (B, N_COND)
    cond_features: torch.Tensor | None = None  # (B, n_features)
    head: int = 0                              # 0 token/controller, RANK, GROUPING, SPLIT
    aux: torch.Tensor | None = None            # head features (rank: (B, R, 2); grouping: (B, G, 3))
    cand: torch.Tensor | None = None           # grouping membership (B, G, K, F)
    link: torch.Tensor | None = None           # FORK: source row per clone; JOIN: winner row


@dataclass
class SampleInfo:
    """Per-sample numeric side information produced while sampling."""

    decompositions: list = field(default_factory=list)
    theta_hints: dict = field(default_factory=dict)
    domain_masked: int = 0
    domain_unavoidable: int = 0
    log_root: bool = False
    log_sign: int = 1                                  # +1: exp(child), -1: -exp(child)
    separations: list = field(default_factory=list)
    linear_slots: list = field(default_factory=list)   # params linear in ln y (variable projection)
    child_losses: list = field(default_factory=list)
    log_child_loss: float | None = None
    child_search: list = field(default_factory=list)  # per searched child: losses, selection


def _copy_info(info: SampleInfo) -> SampleInfo:
    return SampleInfo(list(info.decompositions), dict(info.theta_hints), info.domain_masked,
                      info.domain_unavoidable, info.log_root, info.log_sign, list(info.separations),
                      list(info.linear_slots), list(info.child_losses), info.log_child_loss,
                      list(info.child_search))


def _copy_builder(builder):
    from nsr_engine.domain import Builder

    out = Builder(builder.arrays, builder.n, builder.arity, builder.pow_domain)
    out.frames = [(op, list(kids)) for op, kids in builder.frames]
    out.result, out.worst = builder.result, builder.worst
    return out


@dataclass(eq=False)
class Clone:
    """A row sampling one candidate child for its parent row (child search)."""

    parent: int
    floor: int                 # the child is complete once the stack is this short
    n_open: int                # open separations of the parent at the fork
    queue: list | None = None  # cached child offered again: tokens still to force
    pos: int = 0
    done: bool = False
    stack: list | None = None  # the stack at completion (the parent's continuation)


@dataclass(eq=False)
class Search:
    sep: object
    child: int
    rows: list
    start: int
    key: str | None
    budget: int
    depth: int
    forced: list


@dataclass
class Support:
    """Points a slot target is defined on: the training rows or a level grid."""

    arrays: dict
    n: int
    z: np.ndarray
    variables: tuple | None = None    # level grid: its variables (C order)
    levels: dict | None = None
    kind: str = "rows"

    @property
    def shape(self):
        return tuple(len(self.levels[v]) for v in self.variables)


@dataclass
class Target:
    values: np.ndarray
    support: Support
    tensor: object | None = None      # separable.TargetTensor, computed lazily
    log: bool = False


LOG_PREFIX = {1: ("exp",), -1: ("neg", "exp")}


def log_root_length(key, sign=1) -> int:
    """Length of the LOG root prefix of ``key`` for targets of ``sign`` (0: none)."""
    prefix = LOG_PREFIX.get(sign)
    if prefix is None or tuple(key[:len(prefix)]) != prefix or len(key) <= len(prefix):
        return 0
    return len(prefix)


class SeparationEnv:
    """Fit-wide separation state: Stage-1 analysis, caches and work counters.

    ``log_sign`` is the common sign of the targets: +1 (LOG models ``ln y``,
    export ``exp(child)``), -1 (LOG models ``ln(-y)``, export
    ``-exp(child)``) or 0 (mixed signs or zeros: LOG is masked).
    """

    def __init__(self, config, analysis, features, *, seed=0, counter=None, log_sign=1):
        self.config, self.analysis, self.features = config, analysis, list(features)
        self.seed = seed
        if log_sign not in (-1, 0, 1):
            raise ValueError("log_sign must be -1, 0 or 1")
        self.log_sign = log_sign
        self.cp_cache = dict(analysis.cache) if analysis is not None else {}
        self.child_cache: dict = {}     # (target, group, budget) -> best (loss, tokens, theta)
        self.resolve_cache: dict = {}   # identical span-constrained re-solves (resolve_cache)
        self.grouping_cache: dict = {}
        self.counter = counter if counter is not None else {}
        self.oracle = None
        if config.oracle is not None:
            self.oracle = (int(config.oracle["rank"]),
                           tuple(sorted((tuple(sorted(g)) for g in config.oracle["grouping"]),
                                        key=lambda b: (b[0], len(b)))))

    @property
    def variables(self):
        return self.analysis.variables if self.analysis is not None else ()

    def groupings(self, variables):
        from nsr_engine.separable import groupings

        key = tuple(sorted(variables))
        if key not in self.grouping_cache:
            self.grouping_cache[key] = groupings(key, self.config.max_groupings, self.seed)
        return self.grouping_cache[key]


@dataclass
class Environment:
    """Training-row data the sampler may use. Built from training rows only."""

    arrays: dict
    n: int
    arity: dict
    pow_domain: str = "abs"
    domain_masks: bool = False
    feature_forbidden: list | None = None     # per output token, True to mask
    y: np.ndarray | None = None
    z: np.ndarray | None = None               # standardized features (rows, d)
    decomposition: object | None = None       # DecompositionConfig
    depth_limits: list | None = None
    stats: object | None = None               # FitStats for auxiliary work
    infos: list = field(default_factory=list)
    separation: SeparationEnv | None = None
    z_center: np.ndarray | None = None
    z_scale: np.ndarray | None = None


def _summary_vector(target: np.ndarray | None, parent: np.ndarray, z: np.ndarray):
    """Condition vector and per-feature correlations for a provisional target."""
    cond = np.zeros(N_COND)
    corr = np.zeros(z.shape[1])
    if target is None:
        cond[1] = 1.0
        return cond, corr
    scale = float(np.median(np.abs(target)))
    if not scale > 0:
        scale = float(np.max(np.abs(target))) or 1.0
    pscale = float(np.median(np.abs(parent))) or 1.0
    cond[0] = 1.0
    cond[2] = float(np.mean(target > 0) - np.mean(target < 0))
    cond[3] = float(np.mean(np.abs(target) < 1e-12))
    cond[4:9] = np.arcsinh(np.quantile(target / scale, (0.05, 0.25, 0.5, 0.75, 0.95)))
    cond[9] = math.log10(scale / pscale) / 5
    sd = target.std()
    if sd > 0:
        centered = (target - target.mean()) / sd
        zs = z.std(0)
        ok = zs > 0
        corr[ok] = ((z[:, ok] - z[:, ok].mean(0)) * centered[:, None]).mean(0) / zs[ok]
    return np.nan_to_num(cond), np.nan_to_num(corr)


def _aux_fit(tokens, env: Environment, target: np.ndarray, arrays=None, n=None):
    """Fit a child's constants to a signed target with a stable scaled loss.

    Returns (prediction or None, theta). The loss is
    ``(g - t) / (|t| + s)`` with ``s`` the median magnitude of ``t``, which is
    finite for zero and negative targets. ``arrays``/``n`` default to the
    training rows; a separation child passes its level grid.
    """
    from scipy.optimize import least_squares

    from nsr_engine.progressive import scaled_starts

    arrays = env.arrays if arrays is None else arrays
    n = env.n if n is None else n
    program = compile_prefix(tokens, features=list(arrays), pow_domain=env.pow_domain)
    if program is None:
        return None, ()
    s = float(np.median(np.abs(target))) or 1.0
    weight = 1.0 / (np.abs(target) + s)
    extra = env.stats.extra if env.stats is not None else {}

    def predict(theta):
        extra["decomposition_evaluations"] = extra.get("decomposition_evaluations", 0) + 1
        with np.errstate(all="ignore"):
            out = program.evaluate(arrays, theta, n)
        if out is None or not np.isfinite(out).all():
            return None
        return np.broadcast_to(out, (n,)).astype(np.float64)

    m = program.n_params
    if not m:
        return predict(np.zeros(0)), ()
    starts = [np.ones(m)] + scaled_starts(program, arrays, np.abs(target) + s)
    best, best_loss = None, np.inf
    for start in starts:
        out = predict(start)
        if out is not None:
            loss = float(np.sum(((out - target) * weight) ** 2))
            if loss < best_loss:
                best, best_loss = start, loss
    if best is None:
        return None, ()

    def residual(theta):
        out = predict(theta)
        return np.full(n, 1e6) if out is None else (out - target) * weight

    try:
        with np.errstate(all="ignore"):
            fitted = least_squares(residual, best, max_nfev=env.decomposition.child_fit_nfev).x
    except (ValueError, ArithmeticError):
        fitted = best
    out = predict(fitted)
    if out is None:
        fitted, out = best, predict(best)
    return out, tuple(map(float, fitted))


# ---------------------------------------------------------------------------
# Separation helpers (numerics only; every structural choice is sampled)
# ---------------------------------------------------------------------------


def separation_layout(rank: int, groups: int):
    """Prefix layout of ``C0 + sum_r C_r * prod_g child_{r,g}``.

    Returns a list of ``("tok", token, depth)`` and ``("child", r, g, depth)``
    items in prefix order, depths relative to the slot.
    """
    seq: list = [("tok", "+", 0), ("tok", "C", 1)]

    def prod(r, g, d):
        if g == groups - 1:
            seq.append(("child", r, g, d))
            return
        seq.append(("tok", "*", d))
        seq.append(("child", r, g, d + 1))
        prod(r, g + 1, d + 1)

    def term(r, d):
        seq.append(("tok", "*", d))
        seq.append(("tok", "C", d + 1))
        prod(r, 0, d + 1)

    def total(r, d):
        if r == rank - 1:
            term(r, d)
            return
        seq.append(("tok", "+", d))
        term(r, d + 1)
        total(r + 1, d + 1)

    total(0, 1)
    return seq


def _layout_needs(rank, groups):
    seq = separation_layout(rank, groups)
    fixed = sum(1 for item in seq if item[0] == "tok")
    consts = sum(1 for item in seq if item[0] == "tok" and item[1] == "C")
    op_depth = max(item[2] for item in seq if item[0] == "tok" and item[1] != "C")
    child_depth = max(item[3] for item in seq if item[0] == "child")
    return fixed, consts, op_depth, child_depth


def _feasible(rank, groups, avail, free, depth, limit, min_room=1):
    fixed, consts, op_depth, child_depth = _layout_needs(rank, groups)
    return (fixed + rank * groups * min_room <= avail and consts <= free
            and depth + op_depth < limit and depth + child_depth <= limit)


@dataclass(eq=False)
class Slot:
    parent: int
    arg: int
    depth: int
    level: int
    regions: tuple
    cond_id: int | None
    target_id: int | None
    variables: frozenset | None = None
    tokens: tuple = ()                 # EMIT entries: fixed tokens
    sep: object = None                 # separation state (heads, children, emits)
    child: int = -1                    # child index within a separation
    is_root: bool = False

    @property
    def need(self) -> int:
        return len(self.tokens) if self.level == EMIT else 1

    @property
    def reserve(self) -> int:
        return sum(1 for t in self.tokens if t == "C") if self.level == EMIT else 0


@dataclass(eq=False)
class SepState:
    slot: Slot
    target: Target
    tensor: object
    avail: int
    free: int
    base: int = 0                       # stack size below the separated slot
    rank: int = 0
    grouping: tuple = ()
    split: float = 1.0
    start: int = 0                      # tree position of the separation
    children: list = field(default_factory=list)     # (r, g)
    starts: dict = field(default_factory=dict)       # child -> tree start
    ends: dict = field(default_factory=dict)         # child -> tree end
    scale_positions: list = field(default_factory=list)
    constraints: dict = field(default_factory=dict)  # (mode, col) -> basis
    raw: list | None = None
    offset: float = 0.0
    fitted: dict = field(default_factory=dict)       # child -> (pred, theta, loss)
    supports: list = field(default_factory=list)     # per group
    closed: bool = False
    coefficients: dict = field(default_factory=dict)
    error: float | None = None
    failed: set = field(default_factory=set)         # ranks with a failed child (fallback)


class GuidedPolicy(PrefixPolicy):
    def __init__(self, lib, embed, hidden, hierarchical, *, context_width=None,
                 n_features=0, feature_tokens=True, decomposition=None, binary_ops=(),
                 separation=None):
        super().__init__(lib, embed, hidden, hierarchical)
        v_out = len(lib.vocab) - 1
        # Derived from the current vocabulary, so keep these out of checkpoints.
        feature_ids = torch.nonzero(lib.feature_mask, as_tuple=True)[0]
        self.register_buffer("feature_ids", feature_ids, persistent=False)
        self.feature_names = [lib.vocab[i] for i in feature_ids.tolist()]
        self.decomp_actions = []
        self.separation = separation if (separation is not None and hierarchical) else None
        self.log_action = self.sep_action = None
        if decomposition is not None and hierarchical:
            ops = [op for op in decomposition.operators if op in binary_ops]
            self.decomp_actions = [(op, s) for op in ops for s in decomposition.splits]
        n_new = 0
        if self.separation is not None:
            base = len(lib.vocab) + len(self.decomp_actions)
            if self.separation.log_root:
                self.log_action = base + n_new
                n_new += 1
            if self.separation.separate:
                self.sep_action = base + n_new
                n_new += 1
        self.conditioned = bool(self.decomp_actions) or self.separation is not None
        if self.decomp_actions or n_new:
            from nsr_engine.engine import _GRUPolicy

            # Larger controller: tokens, DEFER, decompositions, LOG, SEPARATE,
            # then (separation) one embedding per head choice, then its start.
            n_out = len(lib.vocab) + len(self.decomp_actions) + n_new
            self.controller = _GRUPolicy(n_out + 1, embed, hidden)
            if self.separation is not None:
                s = self.separation
                # One controller embedding per head choice: ranks, grouping
                # candidates (by index) and budget splits, then the start.
                self.head_base = {RANK: n_out, GROUPING: n_out + s.max_rank,
                                  SPLIT: n_out + s.max_rank + s.max_groupings}
                n_embed = n_out + s.max_rank + s.max_groupings + len(s.budget_splits) + 1
                self.controller.embed = nn.Embedding(n_embed, embed)
                self.rank_head = nn.Linear(hidden, s.max_rank)
                self.rank_aux = nn.Linear(N_RANK_AUX, 1)
                self.group_query = nn.Linear(hidden, embed)
                self.group_phi = nn.Linear(embed, embed)
                self.group_aux = nn.Linear(N_GROUP_AUX, 1)
                self.split_head = nn.Linear(hidden, len(s.budget_splits))
            self.cond_controller = nn.Linear(N_COND, hidden)
            self.cond_decoder = nn.Linear(N_COND, hidden)
            self.cond_feature = nn.Parameter(torch.zeros(1))
        self.controller_start = (self.controller.embed.num_embeddings - 1) if hierarchical else None
        if hierarchical and not (self.decomp_actions or n_new):
            self.controller_start = len(lib.vocab)
        self.encoder = None
        self.summary: Summary | None = None
        if context_width is not None:
            self.encoder = DatasetEncoder(context_width)
            self.init_decoder = nn.Linear(context_width, hidden)
            self.bias_decoder = nn.Linear(context_width, v_out)
            if hierarchical:
                n_ctrl = self.controller.proj.out_features
                self.init_controller = nn.Linear(context_width, hidden)
                self.bias_controller = nn.Linear(context_width, n_ctrl)
            self.feature_tokens = feature_tokens and len(self.feature_ids) > 0
            if self.feature_tokens:
                self.query = nn.Linear(hidden, context_width, bias=False)
                self.key_embed = nn.Linear(context_width, embed, bias=False)
                if n_features != len(self.feature_ids):
                    raise ValueError("feature count does not match the vocabulary")
                lookup = feature_ids.new_full((len(lib.vocab),), -1)
                lookup[feature_ids] = torch.arange(n_features, device=feature_ids.device)
                self.register_buffer("feature_lookup", lookup, persistent=False)

    # -- helpers ------------------------------------------------------------
    def restart_heads(self, seed: int) -> None:
        """Re-initialize the separation heads and the LOG/SEPARATE logits (collapse guard)."""
        if self.separation is None:
            return
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for name in ("rank_head", "rank_aux", "group_query", "group_phi", "group_aux", "split_head"):
                module = getattr(self, name, None)
                if module is not None:
                    module.reset_parameters()
            proj = self.controller.proj
            bound = 1.0 / math.sqrt(proj.in_features)
            with torch.no_grad():
                for action in (self.log_action, self.sep_action):
                    if action is not None:
                        proj.weight[action].uniform_(-bound, bound)
                        proj.bias[action].uniform_(-bound, bound)

    def _encoded(self):
        if self.encoder is None:
            return None, None
        if self.summary is None:
            raise ValueError("context policy needs a dataset summary")
        return self.encoder(self.summary)

    def _step(self, level, prev, state, encoded, cond, cond_features, extras):
        context, features = encoded
        gru = self.controller if level else self.decoder
        if level:
            if cond is not None and self.conditioned:
                state = state + torch.tanh(self.cond_controller(cond))
            emb = gru.embed(prev)
            hidden = gru.gru_cell(emb, state)
            logits = gru.proj(hidden)
            if context is not None:
                logits = logits + self.bias_controller(context)
            return logits, hidden
        upper, parent, argument, budget = extras
        if self.hierarchical:
            inputs = torch.cat((upper, self.decoder.embed(parent), argument[:, None], budget), 1)
            state = state + torch.tanh(self.context(inputs))
        if cond is not None and self.conditioned:
            state = state + torch.tanh(self.cond_decoder(cond))
        emb = gru.embed(prev)
        if context is not None and self.feature_tokens:
            slot = self.feature_lookup[prev]
            is_feature = slot >= 0
            if is_feature.any():
                added = self.key_embed(features)[slot.clamp_min(0)]
                emb = emb + added * is_feature[:, None]
        hidden = gru.gru_cell(emb, state)
        logits = gru.proj(hidden)
        if context is not None:
            logits = logits + self.bias_decoder(context)
            if self.feature_tokens:
                score = self.query(hidden) @ features.T / math.sqrt(features.shape[1])
                logits = logits.index_add(1, self.feature_ids, score)
        if cond_features is not None and self.conditioned and len(self.feature_ids):
            logits = logits.index_add(1, self.feature_ids,
                                      self.cond_feature * cond_features)
        return logits, hidden

    def _head_step(self, head, prev, state, cond, aux, cand):
        """Logits of a separation head from the controller state."""
        if cond is not None:
            state = state + torch.tanh(self.cond_controller(cond))
        hidden = self.controller.gru_cell(self.controller.embed(prev), state)
        if head == RANK:
            logits = self.rank_head(hidden) + self.rank_aux(aux).squeeze(-1)
        elif head == SPLIT:
            logits = self.split_head(hidden)
        else:
            emb = self.decoder.embed(self.feature_ids)
            pooled = torch.einsum("bgkf,fe->bgke", cand, emb)              # mean of group members
            present = (cand.sum(-1) > 0).to(pooled.dtype)                 # (B, G, K)
            phi = torch.tanh(self.group_phi(pooled)) * present[..., None]
            query = self.group_query(hidden)                               # (B, E)
            score = torch.einsum("bgke,be->bg", phi, query) / math.sqrt(query.shape[1])
            logits = score + self.group_aux(aux).squeeze(-1)
        return logits, hidden

    # -- sampling -------------------------------------------------------------
    @torch.no_grad()
    def sample(self, size, max_len, max_depth, max_constants, generator, env=None, forced=None):
        """Sample, or with ``forced`` token sequences build their trace with the
        controller delegating every slot (used for supervised pretraining)."""
        return self._guided(size, max_len, max_depth, max_constants, generator, None, env, forced)

    def replay(self, trace):
        return self._guided(len(trace.tokens), None, None, None, None, trace, None)

    def _guided(self, size, max_len, max_depth, max_constants, generator, trace, env, forced=None):
        device = self.lib.arity.device
        start = self.lib.start_id
        names = ["decoder", "controller"] if self.hierarchical else ["decoder"]
        levels = len(names) + (3 if self.separation is not None else 0)
        encoded = self._encoded()
        context = encoded[0]
        states = [self.decoder.init_hidden(device, size) for _ in names]
        if context is not None:
            states[0] = states[0] + torch.tanh(self.init_decoder(context))
            if self.hierarchical:
                states[1] = states[1] + torch.tanh(self.init_controller(context))
        prev = [torch.full((size,), start, device=device)]
        if self.hierarchical:
            prev.append(torch.full((size,), self.controller_start, device=device))
        entropy = {name: torch.zeros(size, device=device) for name in names}
        total = torch.zeros(size, device=device)
        decisions = []
        n_feat = len(self.feature_ids)
        defer = self.defer
        sep_env = env.separation if env is not None else None
        if trace is None:
            trees = [[] for _ in range(size)]
            rooted = (self.conditioned and env is not None and env.y is not None)
            stacks = [[Slot(start, 0, 1, int(self.hierarchical), (), None, 0 if rooted else None,
                            is_root=True)] for _ in range(size)]
            used = [0] * size
            infos = [SampleInfo() for _ in range(size)]
            rows_support = None
            if env is not None and env.y is not None:
                rows_support = Support(env.arrays, env.n, env.z if env.z is not None
                                       else _standardize_rows(env))
            targets = [[Target(env.y, rows_support)] if rows_support is not None else []
                       for _ in range(size)]
            conds = [[] for _ in range(size)]
            regions = [{} for _ in range(size)]
            builders = None
            if env is not None and env.domain_masks:
                builders = [Builder(env.arrays, env.n, env.arity, env.pow_domain) for _ in range(size)]
            depth_limits = list(env.depth_limits if env is not None and env.depth_limits is not None
                                else [max_depth] * size)
            pending_decomp = [{} for _ in range(size)]  # second-slot key -> decomposition
            open_seps = [[] for _ in range(size)]
            feature_set = set(self.feature_names)
        cfg = sep_env.config if sep_env is not None else None
        # Child search (0.13.1): best-of-K children, sampled by clone rows.
        search_on = bool(trace is None and cfg is not None and cfg.child_search and env is not None)
        min_room = 1
        if trace is None and cfg is not None and cfg.min_child_room > 0 and max_len:
            min_room = max(1, math.ceil(cfg.min_child_room * max_len))
        clones: dict = {}      # clone row -> Clone
        searches: dict = {}    # waiting parent row -> Search
        pending_forks: list = []
        n_rows = [size]
        records: list = []     # per clone: (row, parent, loss, depth, group size, selected)
        head_stats: dict = {}  # per head: [entropy sum, count] (sampling diagnostics)

        def slack_of(i, slot_regions):
            slack = max_len - len(trees[i]) - sum(e.need for e in stacks[i])
            for r in slot_regions:
                pending = sum(e.need for e in stacks[i] if r in e.regions)
                slack = min(slack, regions[i][r] - len(trees[i]) - pending)
            return slack

        def free_of(i):
            return max_constants - used[i] - sum(e.reserve for e in stacks[i])

        def emit(i, token):
            trees[i].append(token)
            if builders is not None:
                builders[i].push(token)
            if token == "C":
                used[i] += 1

        def resolve_second(i):
            """Derive the target of a second child the first time it is reached."""
            entry = stacks[i][-1]
            item = pending_decomp[i].pop(id(entry), None)
            if item is None:
                return
            op, parent, first_start, cond_slot, target_slot = item
            parent_target = parent.values
            support = parent.support
            tokens = trees[i][first_start:]
            info = infos[i]
            g, theta = _aux_fit(tokens, env, parent_target, support.arrays, support.n)
            child = None
            if g is not None:
                with np.errstate(all="ignore"):
                    if op == "+":
                        child = parent_target - g
                    elif op == "-":
                        child = g - parent_target
                    elif op == "*":
                        child = parent_target / g if (np.abs(g) > 1e-9).all() else None
                    else:
                        child = g / parent_target
                if child is not None and not np.isfinite(child).all():
                    child = None
                offset = count_params(trees[i][:first_start])
                for k, value in enumerate(theta):
                    info.theta_hints[offset + k] = value
            vector = _summary_vector(child, parent_target, support.z)
            conds[i][cond_slot] = vector
            targets[i][target_slot] = None if child is None else Target(child, support, log=parent.log)
            info.decompositions.append(dict(op=op, first=tuple(tokens), defined=child is not None))

        # -- separation ---------------------------------------------------------
        def tensor_of(target):
            if sep_env is None or not sep_env.config.separate or target is None:
                return None
            if target.tensor is None:
                target.tensor = _target_tensor(target, sep_env)
            return target.tensor or None

        def drain(i):
            while stacks[i] and stacks[i][-1].level == EMIT:
                if clones and clone_done(i):
                    return
                entry = stacks[i].pop()
                sep = entry.sep
                if entry.child > 0 and entry.child - 1 not in sep.ends:
                    sep.ends[entry.child - 1] = len(trees[i])
                for token in entry.tokens:
                    if token == "C":
                        sep.scale_positions.append(len(trees[i]))
                    emit(i, token)
            if clones and clone_done(i):
                return
            close_finished(i)

        def close_finished(i):
            while open_seps[i] and len(stacks[i]) <= open_seps[i][-1].base:
                sep = open_seps[i].pop()
                last = len(sep.children) - 1
                sep.ends.setdefault(last, len(trees[i]))
                _finish_child(sep, last, trees[i], infos[i], sep_env, env)
                _finalize_separation(sep, trees[i], infos[i], sep_env)

        def resolve_child(i):
            entry = stacks[i][-1]
            sep = entry.sep
            if entry.level not in (DECODER, CONTROLLER) or sep is None or entry.child < 0:
                return
            j = entry.child
            if j in sep.starts:
                return
            if j > 0:
                sep.ends.setdefault(j - 1, len(trees[i]))
                _finish_child(sep, j - 1, trees[i], infos[i], sep_env, env)
            sep.starts[j] = len(trees[i])
            r, g = sep.children[j]
            column = sep.raw[g][:, r]
            from nsr_engine.separable import unit_column

            values, _ = unit_column(column)
            support = sep.supports[g]
            target = Target(values, support)
            targets[i][entry.target_id] = target
            conds[i][entry.cond_id] = _summary_vector(values, sep.target.values, support.z)
            if search_on and i not in clones:
                fork(i, entry, sep, j, values)

        def fork(i, entry, sep, j, values):
            """Start K clone rows that each sample a candidate for child ``j``."""
            r, g = sep.children[j]
            budget = regions[i][entry.regions[-1]] - len(trees[i])
            key = _cache_key(values, sep.grouping[g], budget) if cfg.child_cache_size else None
            offered = []
            if key is not None and cfg.child_cache_offer:
                offered = [list(item[1]) for item in sep_env.child_cache.get(key, [])
                           [:cfg.child_cache_offer]]
            rows = []
            for k in range(cfg.child_samples + len(offered)):
                c = n_rows[0]
                n_rows[0] += 1
                trees.append(list(trees[i]))
                stacks.append(list(stacks[i]))
                used.append(used[i])
                infos.append(_copy_info(infos[i]))
                targets.append(list(targets[i]))
                conds.append(list(conds[i]))
                regions.append(dict(regions[i]))
                if builders is not None:
                    builders.append(_copy_builder(builders[i]))
                depth_limits.append(depth_limits[i])
                pending_decomp.append(dict(pending_decomp[i]))
                open_seps.append(list(open_seps[i]))
                queue = offered[k - cfg.child_samples] if k >= cfg.child_samples else None
                clones[c] = Clone(i, len(stacks[i]) - 1, len(open_seps[i]), queue)
                rows.append(c)
            searches[i] = Search(sep, j, rows, len(trees[i]), key, budget, entry.depth,
                                 [k >= cfg.child_samples for k in range(len(rows))])
            pending_forks.append((i, rows))

        def clone_done(i):
            """Stop a clone once its child is complete (before any parent token)."""
            c = clones.get(i)
            if c is None or c.done or len(stacks[i]) > c.floor:
                return False
            while len(open_seps[i]) > c.n_open:
                sep = open_seps[i].pop()
                last = len(sep.children) - 1
                sep.ends.setdefault(last, len(trees[i]))
                _finish_child(sep, last, trees[i], infos[i], sep_env, env)
                _finalize_separation(sep, trees[i], infos[i], sep_env)
            c.done, c.stack = True, stacks[i]
            stacks[i] = []
            open_seps[i] = []      # the parent's separations stay with the parent
            return True

        def join(i):
            """Fit every candidate, keep the best, continue the parent as the winner."""
            from nsr_engine.separable import unit_column

            search = searches.pop(i)
            sep, j = search.sep, search.child
            r, g = sep.children[j]
            support = sep.supports[g]
            values, _ = unit_column(sep.raw[g][:, r])
            offset = count_params(trees[i][:search.start])
            fits, lengths = [], []
            for k, c in enumerate(search.rows):
                tokens = tuple(trees[c][search.start:])
                extra = None
                if search.forced[k] and search.key is not None:
                    for item in sep_env.child_cache.get(search.key, []):
                        if tuple(item[1]) == tokens:
                            extra = item[2]
                            break
                fits.append(_search_fit(tokens, support, values, sep_env, env, offset,
                                        infos[c].theta_hints, extra))
                lengths.append(len(tokens))
            order = sorted(range(len(fits)), key=lambda k: (fits[k][2] if math.isfinite(fits[k][2])
                                                             else math.inf, lengths[k], k))
            win = order[0]
            w = search.rows[win]
            trees[i], used[i], infos[i] = trees[w], used[w], infos[w]
            targets[i], conds[i], regions[i] = targets[w], conds[w], regions[w]
            if builders is not None:
                builders[i] = builders[w]
            pending_decomp[i] = pending_decomp[w]
            stacks[i] = list(clones[w].stack)
            sep.ends[j] = len(trees[i])
            pred, theta, loss, detail = fits[win]
            _finish_child(sep, j, trees[i], infos[i], sep_env, env, fit=(pred, theta, loss))
            infos[i].child_search.append(dict(
                child=j, group=list(sep.grouping[g]), budget=search.budget,
                losses=[float(f[2]) for f in fits], selected=win, forced=list(search.forced),
                tokens=lengths, r2=detail.get("r2"), max_error=detail.get("max_error"),
                scale=detail.get("scale")))
            for k, c in enumerate(search.rows):
                records.append((c, i, float(fits[k][2]), search.depth, len(sep.grouping[g]), k == win))
            if search.key is not None and cfg.child_cache_size:
                _cache_update(sep_env, search.key, [(fits[k][2], tuple(trees[c][search.start:]),
                                                      fits[k][1]) for k, c in enumerate(search.rows)],
                              cfg.child_cache_size)
            counter = sep_env.counter
            counter["child_searches"] = counter.get("child_searches", 0) + 1
            counter["child_samples"] = counter.get("child_samples", 0) + len(search.rows)
            if search.forced[win]:
                counter["child_cache_wins"] = counter.get("child_cache_wins", 0) + 1
            return w

        def head_features(i, entry):
            """Mask and auxiliary inputs of a separation head decision."""
            sep = entry.sep
            s = self.separation
            depth, limit = entry.depth, depth_limits[i]
            oracle = sep_env.oracle if sep_env is not None else None
            variables = tuple(sep.tensor.variables)
            if oracle is not None and set(v for g in oracle[1] for v in g) != set(variables):
                oracle = None
            if entry.level == RANK:
                feasible = [_feasible(r, 2, sep.avail, sep.free, depth, limit, min_room)
                            for r in range(1, s.max_rank + 1)]
                if min_room > 1:
                    count_binds(feasible, [_feasible(r, 2, sep.avail, sep.free, depth, limit)
                                           for r in range(1, s.max_rank + 1)])
                mask = [ok and (oracle is None or r + 1 == oracle[0]) for r, ok in enumerate(feasible)]
                if not any(mask):
                    mask = feasible
                aux = np.zeros((s.max_rank, N_RANK_AUX))
                table = _table_for(sep, sep_env)
                if table is not None and s.analysis_conditioning:
                    for r in range(1, s.max_rank + 1):
                        errs = [e for (g, rr), e in table.items() if rr == r]
                        if errs:
                            aux[r - 1] = (_error_feature(min(errs)), 1.0)
                return mask, aux, None
            if entry.level == GROUPING:
                parts = sep_env.groupings(variables)
                G = s.max_groupings
                mask = [False] * G
                aux = np.zeros((G, N_GROUP_AUX))
                cand = np.zeros((G, max(1, n_feat), max(1, n_feat)))
                table = _table_for(sep, sep_env)
                index = {name: k for k, name in enumerate(self.feature_names)}
                feasible = [False] * G
                loose = [False] * G
                for c, part in enumerate(parts[:G]):
                    feasible[c] = _feasible(sep.rank, len(part), sep.avail, sep.free, depth, limit,
                                            min_room)
                    if min_room > 1:
                        loose[c] = _feasible(sep.rank, len(part), sep.avail, sep.free, depth, limit)
                    mask[c] = feasible[c] and (oracle is None or part == oracle[1])
                    for k, group in enumerate(part):
                        for v in group:
                            cand[c, k, index[v]] = 1.0 / len(group)
                    err = table.get((part, sep.rank)) if table is not None else None
                    if err is not None and s.analysis_conditioning:
                        aux[c, 0], aux[c, 1] = _error_feature(err), 1.0
                    aux[c, 2] = len(part) / len(variables)
                if min_room > 1:
                    count_binds(feasible, loose)
                if not any(mask):
                    mask = feasible
                return mask, aux, cand
            if min_room > 1:
                fixed = _layout_needs(sep.rank, len(sep.grouping))[0]
                n_children = sep.rank * len(sep.grouping)
                mask = [math.floor(v * (sep.avail - fixed)) >= n_children * min_room
                        for v in s.budget_splits]
                count_binds(mask, [True] * len(mask))
                if any(mask):
                    return mask, None, None
            return [True] * len(s.budget_splits), None, None

        def count_binds(feasible, loose):
            counter = sep_env.counter
            counter["min_room_decisions"] = counter.get("min_room_decisions", 0) + 1
            if any(a != b for a, b in zip(feasible, loose)):
                counter["min_room_binds"] = counter.get("min_room_binds", 0) + 1

        def expand(i, sep, slot_regions):
            """Lay out ``C0 + sum_r C_r prod_g child`` once all heads are chosen."""
            from nsr_engine.separable import group_support

            entry = sep.slot
            k = len(sep.grouping)
            seq = separation_layout(sep.rank, k)
            fixed = sum(1 for item in seq if item[0] == "tok")
            n_children = sep.rank * k
            # The learned split is the fraction of the remaining room the
            # children may use; it is shared equally, earlier children first.
            room = max(n_children, int(math.floor(sep.split * (sep.avail - fixed))))
            budgets = [room // n_children + (c < room % n_children) for c in range(n_children)]
            greedy = cfg is not None and cfg.child_search and cfg.child_budget == "greedy"
            sep.start = len(trees[i])
            tensor = sep.tensor
            sep.supports = []
            for group in sep.grouping:
                arrays = group_support(tensor.levels, group)
                n_points = len(next(iter(arrays.values())))
                full = {name: arrays.get(name, np.full(n_points, _median(env, name)))
                        for name in env.arrays}
                sep.supports.append(Support(full, n_points, _standardize_points(env, full),
                                            tuple(group), {v: tensor.levels[v] for v in group},
                                            kind="levels"))
            result = _decompose(sep, sep_env)
            sep.raw = [np.array(A) for A in result.raw]
            sep.offset = result.offset
            sep.error = result.max_error
            items = []
            position = len(trees[i])
            pending_tokens: list = []
            child = 0
            spent = 0
            for item in seq:
                if item[0] == "tok":
                    pending_tokens.append(item[1])
                    position += 1
                    continue
                if pending_tokens:
                    items.append(Slot(start, 0, entry.depth, EMIT, entry.regions, None, None,
                                      tokens=tuple(pending_tokens), sep=sep, child=child))
                    pending_tokens = []
                _, r, g, rel = item
                spent += budgets[child]
                region = len(regions[i])
                regions[i][region] = position + spent
                if greedy:
                    # Each child may use what is left of the room, keeping
                    # the minimum for every later child.
                    regions[i][region] = position + room - min_room * (n_children - 1 - child)
                conds[i].append(None)
                targets[i].append(None)
                items.append(Slot(start, 0, entry.depth + rel, CONTROLLER if self.hierarchical else DECODER,
                                  entry.regions + (region,), len(conds[i]) - 1, len(targets[i]) - 1,
                                  variables=frozenset(sep.grouping[g]), sep=sep, child=child))
                sep.children.append((r, g))
                child += 1
            sep.base = len(stacks[i])
            for item in reversed(items):
                stacks[i].append(item)
            open_seps[i].append(sep)
            infos[i].separations.append(sep)

        def next_groups():
            if trace is not None:
                yield from trace.decisions
                return
            while any(stacks):
                for upper in reversed(range(levels)):
                    if sep_env is not None:
                        for i in range(len(stacks)):
                            drain(i)
                    if searches:
                        ready = [i for i, srch in searches.items()
                                 if all(clones[c].done for c in srch.rows)]
                        if ready:
                            winners = [join(i) for i in ready]
                            yield link_group(JOIN, ready, winners)
                            for i in ready:
                                drain(i)
                    ids = [i for i, stack in enumerate(stacks) if stack and stack[-1].level == upper
                           and i not in searches]
                    if not ids:
                        continue
                    if env is not None and self.decomp_actions:
                        for i in ids:
                            resolve_second(i)
                    if sep_env is not None:
                        for i in ids:
                            resolve_child(i)
                    if pending_forks:
                        new = [c for _, rows in pending_forks for c in rows]
                        source = [i for i, rows in pending_forks for _ in rows]
                        pending_forks.clear()
                        yield link_group(FORK, new, source)
                        ids = [i for i, stack in enumerate(stacks)
                               if stack and stack[-1].level == upper and i not in searches]
                        if not ids:
                            continue
                    if upper >= RANK:
                        yield head_group(ids, upper)
                        continue
                    parents, args, budgets, masks, cvec, cfeat = [], [], [], [], [], []
                    for i in ids:
                        entry = stacks[i][-1]
                        parent, arg, depth = entry.parent, entry.arg, entry.depth
                        slot_regions, cond_id, target_id = entry.regions, entry.cond_id, entry.target_id
                        slack = slack_of(i, slot_regions)
                        free = free_of(i)
                        limit = depth_limits[i]
                        parents.append(parent)
                        args.append(float(arg))
                        budgets.append([slack / max_len, free / max(1, max_constants)])
                        allowed = [
                            a <= slack and (not a or depth < limit) and c <= free
                            for a, c in zip(self.arity, self.cost)
                        ]
                        if env is not None and env.feature_forbidden is not None:
                            allowed = [ok and not bad for ok, bad in zip(allowed, env.feature_forbidden)]
                        if entry.variables is not None:
                            allowed = [ok and (tok not in feature_set or tok in entry.variables)
                                       for ok, tok in zip(allowed, self.lib.vocab)]
                        if upper:
                            allowed = [ok and a > 0 for ok, a in zip(allowed, self.arity)] + [True]
                            target = None if target_id is None else targets[i][target_id]
                            if self.decomp_actions:
                                for op, _ in self.decomp_actions:
                                    ok = bool(target is not None and slack >= 2 and depth < limit
                                              and (op != "/" or (np.abs(target.values) > 1e-9).all()))
                                    allowed.append(ok)
                            if self.log_action is not None:
                                # exp (or neg exp) plus a child: the root prefix
                                # length in tokens and depth.
                                k = len(LOG_PREFIX.get(sep_env.log_sign, ())) if sep_env else 0
                                allowed.append(bool(entry.is_root and target is not None and k
                                                    and slack >= k and depth + k - 1 < limit))
                            if self.sep_action is not None:
                                tensor = tensor_of(target)
                                ok = (tensor is not None and len(tensor.variables) >= 2
                                      and (self.separation.nested or entry.sep is None)
                                      and _feasible(1, 2, slack + 1, free, depth, limit, min_room))
                                allowed.append(bool(ok))
                        elif builders is not None:
                            leaves = [k for k, ok in enumerate(allowed) if ok and not self.arity[k]]
                            bad = [k for k in leaves if builders[i].would_invalidate(self.lib.vocab[k])]
                            if bad and len(bad) < len(leaves):
                                for k in bad:
                                    allowed[k] = False
                                infos[i].domain_masked += len(bad)
                            elif bad:
                                infos[i].domain_unavoidable += 1
                        masks.append(allowed)
                        if self.conditioned:
                            if cond_id is None:
                                cvec.append(np.zeros(N_COND))
                                cfeat.append(np.zeros(n_feat))
                            else:
                                cvec.append(conds[i][cond_id][0])
                                cfeat.append(conds[i][cond_id][1])
                    group = GuidedDecision(
                        torch.tensor(ids, device=device), bool(upper),
                        torch.tensor(parents, device=device), torch.tensor(args, device=device),
                        torch.tensor(budgets, device=device), torch.tensor(masks, device=device),
                    )
                    if self.conditioned:
                        group.cond = torch.tensor(np.array(cvec), dtype=torch.float32)
                        group.cond_features = torch.tensor(np.array(cfeat), dtype=torch.float32)
                    yield group

        def force_cached(group, rows, level):
            """A clone offering a cached child takes its tokens while the masks allow."""
            actions = group.action.tolist()
            for k, i in enumerate(rows.tolist()):
                c = clones.get(i)
                if c is None or not c.queue:
                    continue
                pick = defer if level else self.lib.token_to_id.get(c.queue[c.pos])
                if pick is None or not bool(group.mask[k, pick]):
                    c.queue = None           # from here on, an ordinary sample
                    continue
                actions[k] = pick
                if not level:
                    c.pos += 1
                    if c.pos >= len(c.queue):
                        c.queue = None
            return torch.tensor(actions, dtype=group.action.dtype)

        def link_group(kind, rows, link):
            n = len(rows)
            return GuidedDecision(
                torch.tensor(rows, dtype=torch.long), False, torch.zeros(n, dtype=torch.long),
                torch.zeros(n), torch.zeros(n, 2), torch.ones(n, 1, dtype=torch.bool),
                action=torch.zeros(n, dtype=torch.long), log_prob=torch.zeros(n), head=kind,
                link=torch.tensor(link, dtype=torch.long))

        def head_group(ids, head):
            masks, auxes, cands, cvec = [], [], [], []
            for i in ids:
                entry = stacks[i][-1]
                mask, aux, cand = head_features(i, entry)
                masks.append(mask)
                auxes.append(aux)
                cands.append(cand)
                cvec.append(conds[i][entry.cond_id][0] if entry.cond_id is not None
                            else np.zeros(N_COND))
            n = len(ids)
            group = GuidedDecision(
                torch.tensor(ids, device=device), True, torch.zeros(n, dtype=torch.long),
                torch.zeros(n), torch.zeros(n, 2), torch.tensor(masks, device=device),
                cond=torch.tensor(np.array(cvec), dtype=torch.float32), head=head)
            if head != SPLIT:
                group.aux = torch.tensor(np.array(auxes), dtype=torch.float32)
            if head == GROUPING:
                group.cand = torch.tensor(np.array(cands), dtype=torch.float32)
            return group

        for group in next_groups():
            rows, level = group.rows, int(group.controller)
            head = getattr(group, "head", 0)
            if head == FORK:
                # New rows copy the policy state of their source rows.
                n_old = len(total)
                if rows.tolist() != list(range(n_old, n_old + len(rows))):
                    raise ValueError("clone rows out of order")
                src = group.link
                states = [torch.cat((st, st[src])) for st in states]
                prev = [torch.cat((pv, pv[src])) for pv in prev]
                total = torch.cat((total, torch.zeros(len(rows), device=device)))
                entropy = {k: torch.cat((v, torch.zeros(len(rows), device=device)))
                           for k, v in entropy.items()}
                if trace is None:
                    decisions.append(group)
                continue
            if head == JOIN:
                # The parent continues from the selected clone: its state, its
                # previous tokens and the log-probability of its child.
                win = group.link
                states = [st.index_copy(0, rows, st[win]) for st in states]
                prev = [pv.index_copy(0, rows, pv[win]) for pv in prev]
                total = total.index_add(0, rows, total[win])
                entropy = {k: v.index_add(0, rows, v[win]) for k, v in entropy.items()}
                if trace is None:
                    decisions.append(group)
                continue
            cond = getattr(group, "cond", None)
            cond_features = getattr(group, "cond_features", None)
            if head:
                logits, hidden = self._head_step(head, prev[1][rows], states[1][rows], cond,
                                                 group.aux, group.cand)
            else:
                logits, hidden = self._step(
                    level, prev[level][rows], states[level][rows], encoded,
                    cond, cond_features,
                    None if level else (states[-1][rows], group.parent, group.argument, group.budget),
                )
            states[level] = states[level].index_copy(0, rows, hidden)
            logp = logits.masked_fill(~group.mask, torch.finfo(logits.dtype).min).log_softmax(1)
            probs = logp.exp()
            if trace is None:
                if forced is None:
                    group.action = torch.multinomial(probs, 1, generator=generator).flatten()
                    if clones and not head:
                        group.action = force_cached(group, rows, level)
                else:
                    picks = [defer if level else self.lib.token_to_id[forced[i][len(trees[i])]]
                             for i in rows.tolist()]
                    group.action = torch.tensor(picks, dtype=torch.long)
                    if not group.mask.gather(1, group.action[:, None]).all():
                        raise ValueError("forced token is not allowed by the grammar masks")
                for i, action in zip(rows.tolist(), group.action.tolist()):
                    entry = stacks[i].pop()
                    parent, arg, depth = entry.parent, entry.arg, entry.depth
                    slot_regions, cond_id, target_id = entry.regions, entry.cond_id, entry.target_id
                    if head:
                        sep = entry.sep
                        if head == RANK:
                            sep.rank = action + 1
                            stacks[i].append(Slot(parent, arg, depth, GROUPING, slot_regions, cond_id,
                                                  target_id, sep=sep))
                        elif head == GROUPING:
                            sep.grouping = sep_env.groupings(sep.tensor.variables)[action]
                            stacks[i].append(Slot(parent, arg, depth, SPLIT, slot_regions, cond_id,
                                                  target_id, sep=sep))
                        else:
                            sep.split = self.separation.budget_splits[action]
                            expand(i, sep, slot_regions)
                    elif level and action == defer:
                        stacks[i].append(Slot(parent, arg, depth, DECODER, slot_regions, cond_id, None,
                                              variables=entry.variables, sep=entry.sep))
                    elif level and action == self.log_action:
                        sign = sep_env.log_sign
                        for token in LOG_PREFIX[sign]:
                            emit(i, token)
                        infos[i].log_root = True
                        infos[i].log_sign = sign
                        logy = np.log(sign * targets[i][target_id].values)
                        support = targets[i][target_id].support
                        conds[i].append(_summary_vector(logy, targets[i][target_id].values, support.z))
                        root_tensor = sep_env.analysis.log_tensor if sep_env.analysis is not None else None
                        targets[i].append(Target(logy, support, tensor=root_tensor or False, log=True))
                        stacks[i].append(Slot(parent, 0, depth + len(LOG_PREFIX[sign]), CONTROLLER,
                                              slot_regions, len(conds[i]) - 1, len(targets[i]) - 1))
                    elif level and action == self.sep_action:
                        target = targets[i][target_id]
                        sep = SepState(entry, target, tensor_of(target),
                                       avail=slack_of(i, slot_regions), free=free_of(i))
                        stacks[i].append(Slot(parent, arg, depth, RANK, slot_regions, cond_id,
                                              target_id, sep=sep))
                    elif level and action > defer:
                        op, split = self.decomp_actions[action - defer - 1]
                        token = self.lib.token_to_id[op]
                        slack = slack_of(i, slot_regions) - 1  # undo the pop
                        first_budget = min(max(1, round(split * slack)), slack - 1)
                        region = len(regions[i])
                        regions[i][region] = len(trees[i]) + 1 + first_budget
                        first_start = len(trees[i]) + 1
                        trees[i].append(op)
                        if builders is not None:
                            builders[i].push(op)
                        conds[i].append(None)
                        targets[i].append(None)
                        second = Slot(token, 1, depth + 1, CONTROLLER, slot_regions, len(conds[i]) - 1,
                                      len(targets[i]) - 1, variables=entry.variables, sep=entry.sep)
                        first = Slot(token, 0, depth + 1, CONTROLLER, slot_regions + (region,), cond_id,
                                     None, variables=entry.variables, sep=entry.sep)
                        stacks[i].append(second)
                        stacks[i].append(first)
                        pending_decomp[i][id(second)] = (op, targets[i][target_id], first_start,
                                                         len(conds[i]) - 1, len(targets[i]) - 1)
                    else:
                        trees[i].append(self.lib.vocab[action])
                        if builders is not None:
                            builders[i].push(self.lib.vocab[action])
                        used[i] += self.cost[action]
                        for child in reversed(range(self.arity[action])):
                            stacks[i].append(Slot(action, child, depth + 1, int(bool(level)),
                                                  slot_regions, cond_id, None,
                                                  variables=entry.variables, sep=entry.sep))
                    if sep_env is not None:
                        drain(i)
            assert group.action is not None
            ctrl_action = group.action
            if head:
                ctrl_action = group.action + self.head_base[head]
            prev[level] = prev[level].index_copy(0, rows, ctrl_action)
            chosen = logp.gather(1, group.action[:, None]).flatten()
            total = total.index_add(0, rows, chosen)
            name = names[level]
            entropy[name] = entropy[name].index_add(0, rows, -(probs * logp).sum(1))
            if self.separation is not None and level:
                _head_entropy(self, head, group.mask, probs, logp, head_stats)
            if trace is None:
                group.log_prob = chosen
                decisions.append(group)

        extra = None
        if self.separation is not None:
            extra = dict(head_entropy={k: v[0] / v[1] for k, v in head_stats.items() if v[1]})
        if len(total) > size:
            extra = extra if extra is not None else {}
            extra["clone_log_prob"] = total[size:]
            total = total[:size]
            entropy = {k: v[:size] for k, v in entropy.items()}
        if trace is not None:
            return Trace(trace.tokens, trace.decisions, total, entropy, extra)
        if env is not None:
            if sep_env is not None:
                for i in range(size):
                    _log_child_fit(trees[i], infos[i], targets[i], sep_env, env)
            env.infos = infos[:size]
            env.child_records = records
        return Trace(list(map(tuple, trees[:size])), decisions, total, entropy, extra)


# ---------------------------------------------------------------------------
# Separation numerics used by the sampler
# ---------------------------------------------------------------------------


def _median(env, name):
    return float(np.median(env.arrays[name]))


def _centers(env):
    if env.z_center is None or env.z_scale is None:
        from nsr_engine._structure import robust_scale

        values = [np.asarray(env.arrays[k], dtype=np.float64) for k in env.arrays]
        env.z_center = np.array([np.median(v) for v in values])
        env.z_scale = np.array([robust_scale(v) for v in values])
    return env.z_center, env.z_scale


def _standardize_rows(env):
    center, scale = _centers(env)
    matrix = np.column_stack([env.arrays[k] for k in env.arrays])
    return np.arcsinh((matrix - center) / scale)


def _standardize_points(env, arrays):
    center, scale = _centers(env)
    matrix = np.column_stack([arrays[k] for k in env.arrays])
    z = np.arcsinh((matrix - center) / scale)
    return np.nan_to_num(z)


def _error_feature(err: float) -> float:
    """Map a maximum absolute log error to [0, ~1]: larger means more separable."""
    return float(-math.log10(max(err, 1e-8)) / 8.0)


def _target_tensor(target: Target, sep_env: SeparationEnv):
    """Tensor of a slot target on a product grid, or False if there is none."""
    from nsr_engine.separable import TargetTensor

    support = target.support
    if support.kind == "levels":
        values = np.asarray(target.values).reshape(support.shape)
        return TargetTensor(tuple(support.variables), dict(support.levels), values,
                            np.ones(values.shape, dtype=bool))
    analysis = sep_env.analysis
    if analysis is None or analysis.support is None:
        return False
    values = np.asarray(target.values)
    for root in (analysis.log_tensor, analysis.y_tensor):
        if (root is not None and root.rows is not None and len(root.rows) == len(values)
                and np.array_equal(root.rows, values)):
            return root
    if analysis.support.source != "grid":
        return False
    grid = analysis.support
    if len(target.values) != len(grid.index):
        return False
    values, mask, _ = grid.cell_tensor(np.asarray(target.values, dtype=np.float64))
    return TargetTensor(analysis.variables, dict(zip(analysis.variables, grid.levels)), values,
                        mask, grid, np.asarray(target.values))


def _table_for(sep, sep_env):
    analysis = sep_env.analysis
    if analysis is None or sep.tensor is not analysis.table_tensor:
        return None
    return analysis.table


def _grouped_scale(tensor, grouping):
    """Per-cell objective denominators of a root ``y`` tensor, grouped (or None)."""
    from nsr_engine.separable import group_tensor

    if tensor.scale is None:
        return None
    return group_tensor(np.where(tensor.mask, tensor.scale, 1.0), list(tensor.variables), grouping)


def _decompose(sep: SepState, sep_env: SeparationEnv):
    """Initial CP factors of the slot target for the chosen rank and grouping."""
    from nsr_engine.separable import cp_als, group_tensor

    tensor = sep.tensor
    key = (tensor.key(), sep.grouping, sep.rank)
    cached = sep_env.cp_cache.get(key)
    if cached is not None:
        return cached
    c = sep_env.config
    variables = list(tensor.variables)
    G = group_tensor(np.where(tensor.mask, tensor.values, 0.0), variables, sep.grouping)
    M = group_tensor(tensor.mask, variables, sep.grouping)
    counter: dict = {}
    result = cp_als(G, M, sep.rank, starts=c.als_starts, iterations=c.als_iterations,
                    lawson=c.lawson_iterations, seed=sep_env.seed + sep.rank, counter=counter,
                    scale=_grouped_scale(tensor, sep.grouping))
    if c.cp_refine_iterations:
        from nsr_engine.separable import cp_refine

        result = cp_refine(G, M, result, iterations=c.cp_refine_iterations,
                           scale=_grouped_scale(tensor, sep.grouping), counter=counter)
    _count_work(sep_env, counter, None)
    sep_env.cp_cache[key] = result
    return result


def _count_work(sep_env, counter, n_rows):
    total = sep_env.counter
    total["als_sweeps"] = total.get("als_sweeps", 0) + counter.get("als_sweeps", 0)
    total["als_cells"] = total.get("als_cells", 0) + counter.get("als_cells", 0)
    total["child_evaluations"] = total.get("child_evaluations", 0) + counter.get("evaluations", 0)
    total["child_points"] = total.get("child_points", 0) + counter.get("evaluations", 0) * (n_rows or 0)


def _child_fit(tokens, support, values, sep_env, env, hint_offset, hints):
    from nsr_engine.progressive import scaled_starts
    from nsr_engine.separable import absolute_minimax

    program = compile_prefix(tokens, features=list(support.arrays), pow_domain=env.pow_domain)
    if program is None:
        return None, (), np.inf
    m = program.n_params
    starts = []
    if m:
        if any(hint_offset + k in hints for k in range(m)):
            starts.append(np.array([hints.get(hint_offset + k, 1.0) for k in range(m)]))
        s = float(np.median(np.abs(values))) or 1.0
        starts += [np.ones(m)] + scaled_starts(program, support.arrays, np.abs(values) + s)
    counter: dict = {}
    out = absolute_minimax(program, support.arrays, support.n, values, starts,
                           iterations=sep_env.config.child_fit_iterations,
                           loss=sep_env.config.child_loss, counter=counter)
    _count_work(sep_env, counter, support.n)
    return out


def _finish_child(sep: SepState, j: int, tree, info: SampleInfo, sep_env, env, fit=None):
    """Fit completed child ``j`` and re-solve the remaining factors around it.

    ``fit`` is a fit already made (child search); it is used as is.
    """
    from nsr_engine.separable import cp_als, group_tensor, unit_column

    if j in sep.fitted or j < 0 or j >= len(sep.children):
        return
    r, g = sep.children[j]
    start, end = sep.starts.get(j), sep.ends.get(j)
    if start is None or end is None:
        return
    tokens = tuple(tree[start:end])
    support = sep.supports[g]
    values, _ = unit_column(sep.raw[g][:, r])
    offset = count_params(tree[:start])
    if fit is None:
        fit = _child_fit(tokens, support, values, sep_env, env, offset, info.theta_hints)
    pred, theta, loss = fit
    sep.fitted[j] = (pred, theta, loss)
    if pred is None or not np.isfinite(pred).all():
        info.child_losses.append(math.inf)
        if sep_env.config.failed_child_fallback:
            _fallback_child(sep, r, tokens, support, info, offset, env)
        return
    info.child_losses.append(float(loss))
    for k, value in enumerate(theta):
        info.theta_hints[offset + k] = value
    basis = pred[:, None]
    if sep_env.config.span_offset:
        basis = np.column_stack((pred, np.ones(len(pred))))
    if not np.any(np.abs(basis) > 0):
        return
    sep.constraints[(g, r)] = basis
    tensor = sep.tensor
    variables = list(tensor.variables)
    G = group_tensor(np.where(tensor.mask, tensor.values, 0.0), variables, sep.grouping)
    M = group_tensor(tensor.mask, variables, sep.grouping)
    counter: dict = {}
    c = sep_env.config
    key = _resolve_key(tensor, sep) if c.resolve_cache else None
    result = sep_env.resolve_cache.get(key) if key is not None else None
    if result is not None:
        sep_env.counter["resolve_cache_hits"] = sep_env.counter.get("resolve_cache_hits", 0) + 1
    else:
        try:
            result = cp_als(G, M, sep.rank, starts=1, iterations=c.resolve_iterations,
                            lawson=min(c.lawson_iterations, 2), constraints=sep.constraints,
                            init=sep.raw, init_offset=sep.offset, seed=sep_env.seed, counter=counter,
                            scale=_grouped_scale(tensor, sep.grouping))
        except (np.linalg.LinAlgError, ValueError):
            sep.constraints.pop((g, r), None)
            return
        _count_work(sep_env, counter, None)
        if key is not None:
            if len(sep_env.resolve_cache) >= 4096:
                sep_env.resolve_cache.clear()
            sep_env.resolve_cache[key] = result
    sep.raw = [np.array(A) for A in result.raw]
    sep.offset = result.offset
    sep.error = result.max_error
    sep.coefficients = {key: np.array(v) for key, v in result.coefficients.items()}


def _finalize_separation(sep: SepState, tree, info: SampleInfo, sep_env):
    """Hints for the outer scales: ``C0 = offset``, ``C_r = prod_g c_{g,r}``."""
    if sep.closed:
        return
    sep.closed = True
    positions = sep.scale_positions
    if not positions:
        return
    slots = [count_params(tree[:p]) for p in positions]
    info.theta_hints[slots[0]] = float(sep.offset)
    for r in range(sep.rank):
        scale = 1.0
        for g in range(len(sep.grouping)):
            c = sep.coefficients.get((g, r))
            if c is None:
                # Unconstrained column (its child failed): fall back to its RMS.
                scale *= float(np.sqrt(np.mean(sep.raw[g][:, r] ** 2))) or 1.0
            else:
                scale *= float(c[0])
        info.theta_hints[slots[1 + r]] = scale
        if r in sep.failed:
            # A rank term with a failed child starts switched off, so the
            # candidate stays fittable; the joint fit may switch it on.
            info.theta_hints[slots[1 + r]] = 0.0
    if sep.target.log and sep.slot.target_id is not None and _is_log_child(sep, tree, sep_env.log_sign):
        info.linear_slots = slots


def _is_log_child(sep, tree, sign=1):
    k = log_root_length(tree, sign)
    return bool(k) and sep.start == k


def _log_child_fit(tree, info: SampleInfo, targets, sep_env, env):
    """Absolute minimax fit of the whole ``ln(±y)`` child (a hint, not a score)."""
    k = log_root_length(tree, info.log_sign)
    if not info.log_root or not k:
        return
    target = targets[1] if len(targets) > 1 else None
    if target is None:
        return
    support = target.support
    pred, theta, loss = _child_fit(tuple(tree[k:]), support, target.values, sep_env, env, 0,
                                   info.theta_hints)
    if pred is None:
        return
    info.log_child_loss = float(loss)
    for k, value in enumerate(theta):
        info.theta_hints[k] = value


def _resolve_key(tensor, sep) -> str:
    """Everything a warm-started span-constrained re-solve depends on."""
    import hashlib

    h = hashlib.sha1(repr((tensor.key(), sep.grouping, sep.rank, float(sep.offset))).encode())
    for A in sep.raw:
        h.update(np.ascontiguousarray(A, dtype=np.float64).tobytes())
    for k in sorted(sep.constraints):
        h.update(repr(k).encode())
        h.update(np.ascontiguousarray(sep.constraints[k], dtype=np.float64).tobytes())
    return h.hexdigest()


def _fallback_child(sep, r, tokens, support, info, offset, env):
    """Safe constants for a child whose fit failed, and its rank term marked off."""
    from nsr_engine.progressive import safe_starts

    program = compile_prefix(tokens, features=list(support.arrays), pow_domain=env.pow_domain)
    sep.failed.add(r)
    if program is None or not program.n_params:
        return
    starts = safe_starts(program, support.arrays, None)
    for k, value in enumerate(starts[0]):
        info.theta_hints[offset + k] = float(value)


def _cache_key(values, group, budget) -> str:
    """Child-cache key: the quantized unit target column, the group and the room."""
    import hashlib

    q = np.round(np.asarray(values, dtype=np.float64) * 100).astype(np.int64)
    h = hashlib.sha1(q.tobytes())
    h.update(repr((tuple(group), int(budget), q.shape)).encode())
    return h.hexdigest()[:20]


def _cache_update(sep_env, key, items, size):
    best = list(sep_env.child_cache.get(key, []))
    for loss, tokens, theta in items:
        if not math.isfinite(loss) or any(tuple(b[1]) == tuple(tokens) for b in best):
            continue
        best.append((float(loss), tuple(tokens), tuple(theta)))
    best.sort(key=lambda b: (b[0], len(b[1]), b[1]))
    sep_env.child_cache[key] = best[:size]


def _search_fit(tokens, support, values, sep_env, env, hint_offset, hints, extra=None):
    """Child-search fit: (inner prediction, inner theta, loss, details).

    The loss is ``max |a * f - t|`` over the level grid, with the child's outer
    scale ``a`` free (``child_projection``; plus an offset with
    ``span_offset``): the separated layout absorbs ``a`` in ``C_r``. Each start
    gets its least-squares ``a`` (variable projection), then the SLP refines
    ``a`` and the child's constants together.
    """
    from nsr_engine.progressive import safe_starts, scaled_starts
    from nsr_engine.separable import absolute_minimax

    cfg = sep_env.config
    features = list(support.arrays)
    program = compile_prefix(tokens, features=features, pow_domain=env.pow_domain)
    if program is None:
        return None, (), math.inf, {}
    m = program.n_params
    starts = []
    if m:
        if any(hint_offset + k in hints for k in range(m)):
            starts.append(np.array([hints.get(hint_offset + k, 1.0) for k in range(m)]))
        if extra is not None and len(extra) == m:
            starts.append(np.asarray(extra, dtype=np.float64))
        s = float(np.median(np.abs(values))) or 1.0
        starts += [np.ones(m)] + scaled_starts(program, support.arrays, np.abs(values) + s)
        starts += safe_starts(program, support.arrays, None)
    else:
        starts = [np.zeros(0)]
    counter: dict = {}
    n = support.n
    if not cfg.child_projection:
        pred, theta, loss = absolute_minimax(program, support.arrays, n, values,
                                             starts if m else [], iterations=cfg.child_search_iterations,
                                             loss=cfg.child_loss, counter=counter)
        _count_work(sep_env, counter, n)
        return pred, theta, loss, _fit_detail(pred, values, 1.0, 0.0) if pred is not None else {}
    lead = ("+", "C", "*", "C") if cfg.span_offset else ("*", "C")
    wrapped = compile_prefix(lead + tuple(tokens), features=features, pow_domain=env.pow_domain)
    k0 = len(lead) // 2
    outer = []
    for start in starts:
        with np.errstate(all="ignore"):
            f = program.evaluate(support.arrays, start, n)
        counter["evaluations"] = counter.get("evaluations", 0) + 1
        if f is None:
            continue
        f = np.broadcast_to(np.asarray(f, dtype=np.float64), (n,))
        if not np.isfinite(f).all():
            continue
        basis = np.column_stack((np.ones(n), f)) if cfg.span_offset else f[:, None]
        coef = np.linalg.lstsq(basis, values, rcond=None)[0]
        if not np.isfinite(coef).all():
            continue
        lin = (coef[0], coef[1]) if cfg.span_offset else (coef[0],)
        outer.append(np.r_[lin, start])
    if not outer:
        _count_work(sep_env, counter, n)
        return None, (), math.inf, {}
    # A cached child starts from its stored constants: a short polish suffices.
    iterations = cfg.child_search_iterations
    if extra is not None and len(extra) == m:
        iterations = max(1, iterations // 4)
    pred2, theta2, loss = absolute_minimax(wrapped, support.arrays, n, values, outer,
                                           iterations=iterations, loss=cfg.child_loss,
                                           counter=counter)
    if pred2 is None:
        _count_work(sep_env, counter, n)
        return None, (), math.inf, {}
    inner = tuple(theta2[k0:])
    with np.errstate(all="ignore"):
        pred = program.evaluate(support.arrays, np.asarray(inner), n)
    counter["evaluations"] = counter.get("evaluations", 0) + 1
    _count_work(sep_env, counter, n)
    if pred is None or not np.isfinite(pred).all():
        return None, (), math.inf, {}
    pred = np.broadcast_to(np.asarray(pred, dtype=np.float64), (n,)).copy()
    scale = theta2[k0 - 1]
    offset = theta2[0] if cfg.span_offset else 0.0
    return pred, inner, float(loss), _fit_detail(pred, values, scale, offset)


def _fit_detail(pred, values, scale, offset):
    model = scale * pred + offset
    resid = model - values
    total = float(np.sum((values - values.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / total if total > 0 else float(np.all(resid == 0))
    return dict(r2=r2, max_error=float(np.max(np.abs(resid))), scale=float(scale))


def _head_entropy(policy, head, mask, probs, logp, stats):
    """Per-head entropy diagnostics: rank, grouping, budget, LOG and SEPARATE."""
    if head:
        name = HEAD_NAMES.get(head)
        if name is None:
            return
        h = -(probs * logp).sum(1)
        item = stats.setdefault(name, [0.0, 0])
        item[0] = item[0] + h.sum()
        item[1] += len(h)
        return
    for name, action in (("log", policy.log_action), ("separate", policy.sep_action)):
        if action is None:
            continue
        ok = mask[:, action]
        if not bool(ok.any()):
            continue
        p = probs[ok, action].clamp(1e-12, 1 - 1e-12)
        h = -(p * p.log() + (1 - p) * (1 - p).log())
        item = stats.setdefault(name, [0.0, 0])
        item[0] = item[0] + h.sum()
        item[1] += int(ok.sum())


def _copy_decision(d, rows, sel=None, link=None):
    """A copy of decision ``d`` with new row numbers (and ``sel`` of its rows)."""
    def take(v):
        return v if v is None or sel is None else v[sel]

    fields = dict(rows=rows, controller=d.controller, parent=take(d.parent),
                  argument=take(d.argument), budget=take(d.budget), mask=take(d.mask),
                  action=take(d.action),
                  log_prob=None if d.log_prob is None else take(d.log_prob).clone())
    cond = getattr(d, "cond", None)
    cf = getattr(d, "cond_features", None)
    return GuidedDecision(**fields, cond=take(cond), cond_features=take(cf),
                          head=getattr(d, "head", 0), aux=take(getattr(d, "aux", None)),
                          cand=take(getattr(d, "cand", None)),
                          link=link if link is not None else take(getattr(d, "link", None)))


def subset(trace: Trace, keep: list[int]) -> Trace:
    """Trace of the samples ``keep``, rows renumbered, decisions and masks intact.

    Clone rows of child search (rows past the samples) follow their parents:
    they are renumbered in the order of their FORK decisions, which is the
    order replay creates them in.
    """
    index = {old: new for new, old in enumerate(keep)}
    n_rows = len(keep)
    decisions = []
    for d in trace.decisions:
        rows = d.rows.tolist()
        head = getattr(d, "head", 0)
        if head == FORK:
            src = d.link.tolist()
            pick = [k for k, s in enumerate(src) if s in index]
            if not pick:
                continue
            for k in pick:
                index[rows[k]] = n_rows
                n_rows += 1
            sel = torch.tensor(pick, dtype=torch.long)
            decisions.append(_copy_decision(
                d, torch.tensor([index[rows[k]] for k in pick], dtype=torch.long), sel,
                torch.tensor([index[src[k]] for k in pick], dtype=torch.long)))
            continue
        pick = [k for k, r in enumerate(rows) if r in index]
        if not pick:
            continue
        sel = torch.tensor(pick, dtype=torch.long)
        link = None
        if head == JOIN:
            win = d.link.tolist()
            link = torch.tensor([index[win[k]] for k in pick], dtype=torch.long)
        decisions.append(_copy_decision(
            d, torch.tensor([index[rows[k]] for k in pick], dtype=torch.long), sel, link))
    tokens = [trace.tokens[k] for k in keep]
    return Trace(tokens, decisions, torch.zeros(len(keep)), {})


def merge(traces: list[Trace]) -> Trace:
    """One trace of several: samples first, clone rows renumbered after them."""
    decisions, tokens = [], []
    n_samples = sum(len(t.tokens) for t in traces)
    offset, n_rows = 0, n_samples
    for t in traces:
        size = len(t.tokens)
        index = {r: offset + r for r in range(size)}
        for d in t.decisions:
            head = getattr(d, "head", 0)
            rows = d.rows.tolist()
            if head == FORK:
                for r in rows:
                    index[r] = n_rows
                    n_rows += 1
            new_rows = torch.tensor([index[r] for r in rows], dtype=torch.long)
            link = None
            if head in (FORK, JOIN):
                link = torch.tensor([index[r] for r in d.link.tolist()], dtype=torch.long)
            if head in (FORK, JOIN) or n_rows > n_samples:
                decisions.append(_copy_decision(d, new_rows, None, link))
            else:
                copy = GuidedDecision(**{k: getattr(d, k) for k in Decision.__dataclass_fields__},
                                      cond=getattr(d, "cond", None),
                                      cond_features=getattr(d, "cond_features", None),
                                      head=getattr(d, "head", 0), aux=getattr(d, "aux", None),
                                      cand=getattr(d, "cand", None))
                copy.rows = d.rows + offset
                decisions.append(copy)
        tokens.extend(t.tokens)
        offset += size
    return Trace(tokens, decisions, torch.zeros(offset), {})
