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

import hashlib
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from nsr_engine._neural_policy import Decision, PrefixPolicy, Trace
from nsr_engine.dataset_encoder import DatasetEncoder, Summary
from nsr_engine.domain import Builder
from nsr_engine.freeconst import compile_prefix, count_params
from nsr_engine.timers import section, timed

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
    size: torch.Tensor | None = None           # 0.13.4: node budget / max_nodes per row (B,)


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
    projected_nodes: int | None = None                # 0.13.2 node-aware budgets
    vp_slots: list = field(default_factory=list)      # 0.13.2: outer C0, C_r slots per separation


def _copy_info(info: SampleInfo) -> SampleInfo:
    return SampleInfo(list(info.decompositions), dict(info.theta_hints), info.domain_masked,
                      info.domain_unavoidable, info.log_root, info.log_sign, list(info.separations),
                      list(info.linear_slots), list(info.child_losses), info.log_child_loss,
                      list(info.child_search), info.projected_nodes, list(info.vp_slots))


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
        self.batch = 0                   # 0.13.3: batch index (cp_refine_every)
        self.unrefined: set = set()      # cp_cache keys decomposed without refinement
        self.selected_prefixes: set = set()   # 0.13.2: prefix + selected child (no-repeat offers)
        self.offer_rng = np.random.default_rng([seed, 31])   # 0.13.2: cache offer rate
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
    max_nodes: int | None = None              # exported-node cap (node-aware budgets)
    row_budgets: list | None = None           # 0.13.4 size targets: node budget per sampled row
    cap_min_room: bool = False                # 0.13.6 size caps: min child room per row's cap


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


def _feasible(rank, groups, avail, free, depth, limit, min_room=1, node_avail=None, min_nodes=1):
    fixed, consts, op_depth, child_depth = _layout_needs(rank, groups)
    ok = (fixed + rank * groups * min_room <= avail and consts <= free
          and depth + op_depth < limit and depth + child_depth <= limit)
    if ok and node_avail is not None:
        from nsr_engine.node_cost import layout_node_cost

        ok = layout_node_cost(rank, groups) + rank * groups * min_nodes <= node_avail
    return ok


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
    ctx: tuple | None = None           # export context (parent token, arg) for node costs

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
    node_avail: int | None = None                    # exported-node room (node-aware budgets)
    node_starts: dict = field(default_factory=dict)  # child -> projected nodes at its start
    node_ctx: tuple = (None, 0, 0)                   # (parent token, arg, parent arity) of the slot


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
        self.log_evidence = None
        if self.separation is not None:
            base = len(lib.vocab) + len(self.decomp_actions)
            if self.separation.log_root:
                self.log_action = base + n_new
                n_new += 1
                if getattr(self.separation, "log_evidence", False):
                    # 0.13.2: the LOG logit sees the best Stage-1 errors in ln y
                    # and in y (zero-initialized: no effect until trained).
                    self.log_evidence = nn.Linear(3, 1)
                    nn.init.zeros_(self.log_evidence.weight)
                    nn.init.zeros_(self.log_evidence.bias)
                    self.register_buffer("log_evidence_x", torch.zeros(3), persistent=False)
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
        # 0.13.4 size targets: the row's node budget (a fraction of max_nodes)
        # enters every step's state. Created last, so the other parameters are
        # initialized exactly as without it.
        self.size_embed = None
        if self.separation is not None and getattr(self.separation, "size_targets", ()):
            self.size_embed = nn.Linear(1, hidden)

    # -- helpers ------------------------------------------------------------
    HEAD_MODULES = {"rank": ("rank_head", "rank_aux"), "grouping": ("group_query", "group_phi", "group_aux"),
                    "budget": ("split_head",)}

    def restart_heads(self, seed: int, heads=None) -> None:
        """Re-initialize separation heads (collapse guard).

        ``heads`` (0.13.2) names the heads to restart: ``rank``, ``grouping``,
        ``budget``, ``log``, ``separate``; ``None`` restarts all of them (0.13.1).
        """
        if self.separation is None:
            return
        names = set(heads) if heads is not None else {"rank", "grouping", "budget", "log", "separate"}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for head, modules in self.HEAD_MODULES.items():
                if head not in names:
                    continue
                for name in modules:
                    module = getattr(self, name, None)
                    if module is not None:
                        module.reset_parameters()
            proj = self.controller.proj
            bound = 1.0 / math.sqrt(proj.in_features)
            with torch.no_grad():
                for head, action in (("log", self.log_action), ("separate", self.sep_action)):
                    if action is not None and head in names:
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
            if self.log_evidence is not None:
                bias = self.log_evidence(self.log_evidence_x)
                logits = logits.index_add(1, torch.tensor([self.log_action]),
                                          bias.expand(len(logits), 1))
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
        head_total = torch.zeros(size, device=device)     # rank, grouping and split heads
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
        # Node-aware budgets (0.13.2): a running projection of exported nodes.
        node_on = bool(trace is None and cfg is not None and cfg.node_budget and env is not None
                       and env.max_nodes)
        if node_on:
            from nsr_engine import export_guard
            from nsr_engine.node_cost import NodeCosts, layout_node_cost, partial_nodes

            nc = NodeCosts(self.lib.vocab[:len(self.arity)], self.arity, env.pow_domain)
            max_nodes = int(env.max_nodes)
            # 0.13.4 size targets: each row's node cap is its episode budget; the
            # minimum child room stays a share of the caller's max_nodes, so a
            # tight budget refuses a split rather than make tiny children.
            row_cap = (list(map(int, env.row_budgets)) if env.row_budgets is not None
                       else [max_nodes] * size)
            min_leaf = nc.min_leaf
            min_nodes = max(min_leaf, math.ceil(cfg.min_child_room * max_nodes)) \
                if cfg.min_child_room > 0 else min_leaf
            # 0.13.6 size caps: the minimum child room is a share of the row's
            # own cap (the episode's cap replaces max_nodes in every budget).
            row_min = None
            if getattr(env, "cap_min_room", False) and env.row_budgets is not None:
                row_min = [max(min_leaf, math.ceil(cfg.min_child_room * c)) if cfg.min_child_room > 0
                           else min_leaf for c in row_cap]
            nodes = [0] * size
            node_regions = [{} for _ in range(size)]
            frames = [[] for _ in range(size)]   # open policy subtrees: [start nodes, has feature, open args]
            # The projection is made exact by an export of the partial tree each
            # time it grows by this many nodes, and when a separation child ends.
            node_stride = max(1, max_nodes // 8)
            next_check = [node_stride] * size
            # 0.13.3: a row whose partial export timed out is not exported
            # again; it only grows, and each attempt would spend the time limit
            # to return the same None (seen: one row, 32 one-second timeouts).
            stalled = [False] * size
            is_feature = [tok in set(self.feature_names) for tok in self.lib.vocab[:len(self.arity)]]
            n_vocab = len(self.arity)        # output tokens (the start token excluded)
            star = self.lib.token_to_id.get("*")
            node_counter = sep_env.counter if sep_env is not None else {}
            exact_projection = getattr(cfg, "node_projection", "current") == "exact"
            if exact_projection:
                node_stride = max(1, max_nodes // 16)
                next_check = [node_stride] * size
        # 0.13.4 size targets: per-row budget fraction seen by the policy.
        sizes = None
        if (trace is None and self.size_embed is not None and env is not None
                and env.row_budgets is not None and env.max_nodes):
            sizes = [float(b) / float(env.max_nodes) for b in env.row_budgets]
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

        def ctx_of(entry):
            if entry.ctx is not None:
                return entry.ctx
            return (entry.parent, entry.arg) if 0 <= entry.parent < n_vocab else (None, 0)

        def near_limit(i):
            """Whether the row's node room is within two correction strides of a limit.

            0.13.6 ``node_projection="exact"``: always, so the running count is
            made exact at every stride and every completed child.
            """
            if exact_projection:
                return True
            regions_i = stacks[i][-1].regions if stacks[i] else ()
            return node_slack_of(i, regions_i) <= 2 * node_stride

        def correct_child(i, sep, j):
            if not node_on:
                return
            # Exact counts only matter near a limit; far from it the
            # projection's error cannot reach the cap before the next check.
            if near_limit(i):
                correct_nodes(i)
            else:
                next_check[i] = nodes[i] + node_stride

        def correct_nodes(i):
            """Make the running node count exact for the tree sampled so far.

            The tree is exported with every slot still to be sampled as a
            placeholder symbol; the count minus the placeholders replaces the
            projection, so what is left gets exactly the room that is left.
            """
            if not node_on:
                return
            if stalled[i]:
                node_counter["node_stalled_skips"] = node_counter.get("node_stalled_skips", 0) + 1
                return
            completion, holes = list(trees[i]), 0
            for e in reversed(stacks[i]):
                if e.level == EMIT:
                    completion += list(e.tokens)
                else:
                    completion.append(f"_q{holes}")
                    holes += 1
            timeouts = export_guard.REFUSALS["timeout"]
            exact = partial_nodes(tuple(completion), tuple(env.arrays), env.pow_domain)
            if exact is None:
                if export_guard.REFUSALS["timeout"] != timeouts:
                    stalled[i] = True
                    node_counter["node_timeouts"] = node_counter.get("node_timeouts", 0) + 1
                return
            node_counter["node_corrections"] = node_counter.get("node_corrections", 0) + 1
            delta = exact - nodes[i]
            node_counter["node_correction_sum"] = node_counter.get("node_correction_sum", 0) + delta
            nodes[i] = exact
            for f in frames[i]:
                f[0] = max(0, f[0] + delta)
            next_check[i] = exact + node_stride

        def log_nodes(sign, pctx):
            """Exported nodes of the LOG prefix (``exp`` or ``neg exp``) in context."""
            total, parent = 0, pctx
            for token in LOG_PREFIX.get(sign, ()):
                t = self.lib.token_to_id.get(token)
                if t is None:
                    total += 1
                    parent = (None, 0)
                    continue
                total += nc.cost(t, *parent)
                parent = (t, 0)
            return total

        def node_token(i, t, ctx):
            """Add token ``t``'s exported cost; a finished subtree without any
            feature exports as one number, so it counts as one node."""
            before = nodes[i]
            nodes[i] += nc.cost(t, *ctx)
            if self.arity[t]:
                frames[i].append([before, is_feature[t], self.arity[t]])
            else:
                has_var = is_feature[t]
                while frames[i]:
                    f = frames[i][-1]
                    f[1] = f[1] or has_var
                    f[2] -= 1
                    if f[2] > 0:
                        break
                    frames[i].pop()
                    has_var = f[1]
                    if not has_var:
                        nodes[i] = f[0] + 1

        def node_need(e):
            # The cheapest leaf in the slot's context (a leaf under "-" exports larger).
            return 0 if e.level == EMIT else nc.leaf(*ctx_of(e))

        def node_slack_of(i, slot_regions):
            slack = row_cap[i] - nodes[i] - sum(node_need(e) for e in stacks[i])
            for r in slot_regions:
                if r in node_regions[i]:
                    pending = sum(node_need(e) for e in stacks[i] if r in e.regions)
                    slack = min(slack, node_regions[i][r] - nodes[i] - pending)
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
                correct_child(i, sep, last)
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
                correct_child(i, sep, j - 1)
            sep.starts[j] = len(trees[i])
            if node_on:
                sep.node_starts[j] = nodes[i]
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
                counter = sep_env.counter
                if offered and cfg.child_cache_offer_prob < 1:
                    # 0.13.2: offer cached children only at this rate (own generator,
                    # so the policy's sampling stream is unchanged).
                    if sep_env.offer_rng.random() >= cfg.child_cache_offer_prob:
                        counter["child_cache_skipped"] = counter.get("child_cache_skipped", 0) + len(offered)
                        offered = []
                if offered and cfg.child_cache_no_repeat:
                    # Never re-force a cached child where this prefix with it was
                    # already selected (it would rebuild an evaluated structure).
                    kept = [t for t in offered if _prefix_hash(trees[i], t) not in sep_env.selected_prefixes]
                    counter["child_cache_duplicates"] = counter.get("child_cache_duplicates", 0) + len(offered) - len(kept)
                    offered = kept
                counter["child_cache_offers"] = counter.get("child_cache_offers", 0) + len(offered)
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
                if node_on:
                    nodes.append(nodes[i])
                    node_regions.append(dict(node_regions[i]))
                    frames.append([list(f) for f in frames[i]])
                    next_check.append(next_check[i])
                    stalled.append(stalled[i])
                    row_cap.append(row_cap[i])
                    if row_min is not None:
                        row_min.append(row_min[i])
                if sizes is not None:
                    sizes.append(sizes[i])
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
                correct_child(i, sep, last)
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
            tp = getattr(sep_env, "throughput", None)
            halving = (tp is not None and tp.child_halving and tp.halving > 0 and cfg.child_projection
                       and len(search.rows) > 1 and cfg.child_search_iterations > 1)
            first_iterations = (min(cfg.child_search_iterations,
                                    max(1, math.ceil(tp.halving * cfg.child_search_iterations)))
                                if halving else None)
            states = []
            for k, c in enumerate(search.rows):
                tokens = tuple(trees[c][search.start:])
                extra = None
                if search.forced[k] and search.key is not None:
                    for item in sep_env.child_cache.get(search.key, []):
                        if tuple(item[1]) == tokens:
                            extra = item[2]
                            break
                state = {} if halving else None
                fits.append(_search_fit(tokens, support, values, sep_env, env, offset,
                                        infos[c].theta_hints, extra, iterations=first_iterations,
                                        state=state))
                states.append(state)
                lengths.append(len(tokens))
            if halving:
                # 0.13.5: successive halving over this child's candidates (the
                # rank rule of throughput.halving); the rest stop here.
                order = sorted(range(len(fits)), key=lambda k: (fits[k][2] if math.isfinite(fits[k][2])
                                                                 else math.inf, lengths[k], k))
                keep = sorted(order[:max(1, math.ceil(tp.halving_keep * len(fits)))])
                counter = sep_env.counter
                counter["child_halving_groups"] = counter.get("child_halving_groups", 0) + 1
                counter["child_halving_stopped"] = (counter.get("child_halving_stopped", 0)
                                                    + len(fits) - len(keep))
                rest = cfg.child_search_iterations - first_iterations
                for k in keep:
                    if rest > 0 and states[k] and states[k].get("wrapped") is not None:
                        c = search.rows[k]
                        tokens = tuple(trees[c][search.start:])
                        more = _search_fit(tokens, support, values, sep_env, env, offset,
                                           infos[c].theta_hints, None, iterations=rest,
                                           resume=states[k]["wrapped"])
                        if math.isfinite(more[2]) and more[2] <= fits[k][2]:
                            fits[k] = more
            selection = None
            if (tuple(cfg.child_select) != ("loss",) or cfg.child_constant_guard > 0
                    or cfg.child_dedupe):
                fits, selection = _select_child(fits, [tuple(trees[c][search.start:]) for c in search.rows],
                                                lengths, support, values, sep_env, env)
                win = selection["selected"]
            else:
                order = sorted(range(len(fits)), key=lambda k: (fits[k][2] if math.isfinite(fits[k][2])
                                                                 else math.inf, lengths[k], k))
                win = order[0]
            w = search.rows[win]
            trees[i], used[i], infos[i] = trees[w], used[w], infos[w]
            targets[i], conds[i], regions[i] = targets[w], conds[w], regions[w]
            if builders is not None:
                builders[i] = builders[w]
            pending_decomp[i] = pending_decomp[w]
            if node_on:
                nodes[i], node_regions[i], frames[i] = nodes[w], node_regions[w], frames[w]
                next_check[i] = next_check[w]
                stalled[i] = stalled[w]
            stacks[i] = list(clones[w].stack)
            sep.ends[j] = len(trees[i])
            pred, theta, loss, detail = fits[win]
            pair = None
            if cfg.child_cache_no_repeat:
                pair = _prefix_hash(trees[i][:search.start], trees[i][search.start:])
                sep_env.selected_prefixes.add(pair)
            _finish_child(sep, j, trees[i], infos[i], sep_env, env, fit=(pred, theta, loss))
            correct_child(i, sep, j)
            infos[i].child_search.append(dict(
                child=j, group=list(sep.grouping[g]), budget=search.budget,
                losses=[float(f[2]) for f in fits], selected=win, forced=list(search.forced),
                tokens=lengths, r2=detail.get("r2"), max_error=detail.get("max_error"),
                scale=detail.get("scale"), **({} if selection is None else dict(selection=selection)),
                **({} if pair is None else dict(pair=pair))))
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
                feasible = [_feasible(r, 2, sep.avail, sep.free, depth, limit, min_room, *node_args(sep, i))
                            for r in range(1, s.max_rank + 1)]
                if node_on:
                    count_node_binds(feasible, [_feasible(r, 2, sep.avail, sep.free, depth, limit, min_room)
                                                for r in range(1, s.max_rank + 1)])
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
                        errs = [e for (g, rr), e in table.items() if rr == r and math.isfinite(e)]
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
                                            min_room, *node_args(sep, i))
                    if min_room > 1:
                        loose[c] = _feasible(sep.rank, len(part), sep.avail, sep.free, depth, limit)
                    mask[c] = feasible[c] and (oracle is None or part == oracle[1])
                    for k, group in enumerate(part):
                        for v in group:
                            cand[c, k, index[v]] = 1.0 / len(group)
                    err = table.get((part, sep.rank)) if table is not None else None
                    if err is not None and math.isfinite(err) and s.analysis_conditioning:
                        aux[c, 0], aux[c, 1] = _error_feature(err), 1.0
                    aux[c, 2] = len(part) / len(variables)
                if min_room > 1:
                    count_binds(feasible, loose)
                if node_on:
                    count_node_binds(feasible, [_feasible(sep.rank, len(p), sep.avail, sep.free, depth,
                                                          limit, min_room) for p in parts[:G]]
                                     + [False] * (G - len(parts[:G])))
                if not any(mask):
                    mask = feasible
                return mask, aux, cand
            if min_room > 1 or node_on:
                fixed = _layout_needs(sep.rank, len(sep.grouping))[0]
                n_children = sep.rank * len(sep.grouping)
                mask = [math.floor(v * (sep.avail - fixed)) >= n_children * min_room
                        for v in s.budget_splits]
                if min_room > 1:
                    count_binds(mask, [True] * len(mask))
                if node_on:
                    skel = layout_node_cost(sep.rank, len(sep.grouping), *sep.node_ctx, env.pow_domain)
                    loose = list(mask)
                    mask = [ok and math.floor(v * (sep.node_avail - skel)) >= n_children * mn(i)
                            for ok, v in zip(mask, s.budget_splits)]
                    count_node_binds(mask, loose)
                if any(mask):
                    return mask, None, None
            return [True] * len(s.budget_splits), None, None

        def node_args(sep, i):
            return (sep.node_avail, mn(i)) if node_on else ()

        def mn(i):
            return min_nodes if row_min is None else row_min[i]

        def count_node_binds(feasible, loose):
            node_counter["node_decisions"] = node_counter.get("node_decisions", 0) + 1
            if any(a != b for a, b in zip(feasible, loose)):
                node_counter["node_binds"] = node_counter.get("node_binds", 0) + 1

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
            if result.normalization.get("failed"):
                sep.failed.update(range(sep.rank))
            items = []
            position = len(trees[i])
            pending_tokens: list = []
            child = 0
            spent = 0
            if node_on:
                skel = layout_node_cost(sep.rank, k, *sep.node_ctx, env.pow_domain)
                nodes[i] += skel
                node_base = nodes[i]
                node_room = max(n_children * min_leaf, int(math.floor(sep.split * (sep.node_avail - skel))))
                node_budgets = [node_room // n_children + (c < node_room % n_children)
                                for c in range(n_children)]
                node_spent = 0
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
                ctx = None
                if node_on:
                    node_spent += node_budgets[child]
                    node_regions[i][region] = node_base + node_spent
                    if greedy:
                        node_regions[i][region] = node_base + node_room - mn(i) * (n_children - 1 - child)
                    # A child is an argument of the skeleton's product.
                    ctx = (star, 0 if g < k - 1 else 1) if star is not None and k > 1 else (None, 0)
                conds[i].append(None)
                targets[i].append(None)
                items.append(Slot(start, 0, entry.depth + rel, CONTROLLER if self.hierarchical else DECODER,
                                  entry.regions + (region,), len(conds[i]) - 1, len(targets[i]) - 1,
                                  variables=frozenset(sep.grouping[g]), sep=sep, child=child, ctx=ctx))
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
                        if node_on:
                            node_slack = node_slack_of(i, slot_regions)
                            pctx = ctx_of(entry)
                            loose = allowed
                            own = nc.leaf(*pctx)
                            allowed = [ok and nc.cost(t, *pctx) + sum(nc.leaf(t, k) for k in range(a)) - own
                                       <= node_slack for t, (ok, a) in enumerate(zip(allowed, self.arity))]
                            if allowed != loose:
                                node_counter["node_masked_steps"] = node_counter.get("node_masked_steps", 0) + 1
                            if not any(allowed):
                                # The sample is already past the node cap (SymPy
                                # rewrote it larger than projected): close it as
                                # fast as possible, with leaves, and report it.
                                leaves = [ok and not a for ok, a in zip(loose, self.arity)]
                                allowed = leaves if any(leaves) else loose
                                node_counter["node_overruns"] = node_counter.get("node_overruns", 0) + 1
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
                                    if ok and node_on:
                                        ok = (nc.cost(self.lib.token_to_id[op], *pctx) + min_leaf
                                              <= node_slack)
                                    allowed.append(ok)
                            if self.log_action is not None:
                                # exp (or neg exp) plus a child: the root prefix
                                # length in tokens and depth.
                                k = len(LOG_PREFIX.get(sep_env.log_sign, ())) if sep_env else 0
                                ok = bool(entry.is_root and target is not None and k
                                          and slack >= k and depth + k - 1 < limit)
                                if ok and node_on:
                                    ok = log_nodes(sep_env.log_sign, pctx) <= node_slack
                                allowed.append(ok)
                            if self.sep_action is not None:
                                tensor = tensor_of(target)
                                ok = (tensor is not None and len(tensor.variables) >= 2
                                      and (self.separation.nested or entry.sep is None)
                                      and _feasible(1, 2, slack + 1, free, depth, limit, min_room,
                                                    *((node_slack + min_leaf, mn(i)) if node_on else ())))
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
                    if sizes is not None:
                        group.size = torch.tensor([sizes[i] for i in ids], dtype=torch.float32)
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
            if sizes is not None:
                group.size = torch.tensor([sizes[i] for i in ids], dtype=torch.float32)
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
                head_total = torch.cat((head_total, torch.zeros(len(rows), device=device)))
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
                head_total = head_total.index_add(0, rows, head_total[win])
                entropy = {k: v.index_add(0, rows, v[win]) for k, v in entropy.items()}
                if trace is None:
                    decisions.append(group)
                continue
            cond = getattr(group, "cond", None)
            cond_features = getattr(group, "cond_features", None)
            state_in = states[1 if head else level][rows]
            size_in = getattr(group, "size", None)
            if size_in is not None and self.size_embed is not None:
                state_in = state_in + torch.tanh(self.size_embed(size_in[:, None]))
            if head:
                logits, hidden = self._head_step(head, prev[1][rows], state_in, cond,
                                                 group.aux, group.cand)
            else:
                logits, hidden = self._step(
                    level, prev[level][rows], state_in, encoded,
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
                        log_ctx = None
                        if node_on:
                            nodes[i] += log_nodes(sign, ctx_of(entry))
                            last = self.lib.token_to_id.get(LOG_PREFIX[sign][-1])
                            log_ctx = (last, 0) if last is not None else (None, 0)
                        stacks[i].append(Slot(parent, 0, depth + len(LOG_PREFIX[sign]), CONTROLLER,
                                              slot_regions, len(conds[i]) - 1, len(targets[i]) - 1,
                                              ctx=log_ctx))
                    elif level and action == self.sep_action:
                        target = targets[i][target_id]
                        sep = SepState(entry, target, tensor_of(target),
                                       avail=slack_of(i, slot_regions), free=free_of(i))
                        if node_on:
                            sep.node_avail = node_slack_of(i, slot_regions)
                            pt, pa = ctx_of(entry)
                            sep.node_ctx = ((self.lib.vocab[pt], pa, int(self.arity[pt]))
                                            if pt is not None else (None, 0, 0))
                        stacks[i].append(Slot(parent, arg, depth, RANK, slot_regions, cond_id,
                                              target_id, sep=sep))
                    elif level and action > defer:
                        op, split = self.decomp_actions[action - defer - 1]
                        token = self.lib.token_to_id[op]
                        slack = slack_of(i, slot_regions) - 1  # undo the pop
                        first_budget = min(max(1, round(split * slack)), slack - 1)
                        region = len(regions[i])
                        regions[i][region] = len(trees[i]) + 1 + first_budget
                        if node_on:
                            node_token(i, token, ctx_of(entry))
                            nslack = node_slack_of(i, slot_regions) - min_leaf
                            first_nodes = min(max(min_leaf, round(split * nslack)), nslack - min_leaf)
                            node_regions[i][region] = nodes[i] + first_nodes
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
                        if node_on:
                            node_token(i, action, ctx_of(entry))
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
                    if node_on and nodes[i] >= next_check[i] and i < len(nodes):
                        if near_limit(i):
                            correct_nodes(i)
                        else:
                            next_check[i] = nodes[i] + node_stride
            assert group.action is not None
            ctrl_action = group.action
            if head:
                ctrl_action = group.action + self.head_base[head]
            prev[level] = prev[level].index_copy(0, rows, ctrl_action)
            chosen = logp.gather(1, group.action[:, None]).flatten()
            total = total.index_add(0, rows, chosen)
            if head:
                head_total = head_total.index_add(0, rows, chosen)
            name = names[level]
            entropy[name] = entropy[name].index_add(0, rows, -(probs * logp).sum(1))
            if self.separation is not None and level:
                _head_entropy(self, head, group.mask, probs, logp, head_stats)
            if trace is None:
                group.log_prob = chosen
                decisions.append(group)

        extra = None
        if self.separation is not None:
            extra = dict(head_entropy={k: v[0] / v[1] for k, v in head_stats.items() if v[1]},
                         head_log_prob=head_total[:size])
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
            if node_on:
                for i in range(size):
                    infos[i].projected_nodes = nodes[i]
                    if exact_projection:
                        # 0.13.6: the complete tree's exact count (generic constants).
                        exact = partial_nodes(tuple(trees[i]), tuple(env.arrays), env.pow_domain)
                        if exact is not None:
                            infos[i].projected_nodes = exact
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


def set_log_evidence(policy, analysis, config, seed=0, counter=None):
    """Fill the LOG evidence input from Stage 1 (0.13.2); returns the errors."""
    if policy.log_evidence is None or analysis is None:
        return None
    evidence = analysis.log_evidence(config, seed, counter)
    if evidence is None:
        return None
    log_err, y_err = evidence
    x = torch.tensor([_error_feature(log_err), _error_feature(y_err),
                      float(np.tanh(math.log10(max(y_err, 1e-12) / max(log_err, 1e-12))))])
    policy.log_evidence_x.copy_(x)
    return dict(log_relative=log_err, y_relative=y_err)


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
    if analysis is None:
        return None
    if sep.tensor is analysis.table_tensor:
        return analysis.table
    if (sep_env.config.log_evidence and analysis.log_tensor is not None
            and sep.tensor is analysis.y_tensor):
        # 0.13.2: a root-y separation under sign-definite targets: the y-space
        # table, computed once per fit when first needed.
        return analysis.y_table(sep_env.config, sep_env.seed, counter=sep_env.counter)
    return None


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
    c = sep_env.config
    refine_now = bool(c.cp_refine_iterations) and sep_env.batch % c.cp_refine_every == 0
    cached = sep_env.cp_cache.get(key)
    hits = "cp_cache_hits" if cached is not None else "cp_cache_misses"
    sep_env.counter[hits] = sep_env.counter.get(hits, 0) + 1
    if cached is not None:
        if not (refine_now and key in sep_env.unrefined):
            return cached
        # 0.13.3 (cp_refine_every): decomposed in a batch without refinement;
        # refined on its first use in a refining batch.
        sep_env.unrefined.discard(key)
        variables = list(tensor.variables)
        G = group_tensor(np.where(tensor.mask, tensor.values, 0.0), variables, sep.grouping)
        M = group_tensor(tensor.mask, variables, sep.grouping)
        counter: dict = {}
        result = _refine(G, M, cached, tensor, sep, sep_env, counter)
        _count_work(sep_env, counter, None)
        sep_env.cp_cache[key] = result
        return result
    variables = list(tensor.variables)
    G = group_tensor(np.where(tensor.mask, tensor.values, 0.0), variables, sep.grouping)
    M = group_tensor(tensor.mask, variables, sep.grouping)
    counter: dict = {}
    try:
        with section("cp_als"):
            result = cp_als(G, M, sep.rank, starts=c.als_starts, iterations=c.als_iterations,
                            lawson=c.lawson_iterations, seed=sep_env.seed + sep.rank, counter=counter,
                            scale=_grouped_scale(tensor, sep.grouping))
        if not (np.isfinite(result.offset) and all(np.isfinite(A).all() for A in result.raw)):
            raise FloatingPointError("non-finite CP factors")
    except _NUMERIC_ERRORS as err:
        # 0.13.2: a numerical failure fails this separation, not the fit.
        _count_work(sep_env, counter, None)
        _numeric_failure(sep_env, "cp_als", err)
        result = _failed_decomposition(G, M, sep.rank)
        sep_env.cp_cache[key] = result
        return result
    if refine_now:
        result = _refine(G, M, result, tensor, sep, sep_env, counter)
    elif c.cp_refine_iterations:
        sep_env.unrefined.add(key)
    _count_work(sep_env, counter, None)
    sep_env.cp_cache[key] = result
    return result


@timed("cp_refine")
def _refine(G, M, result, tensor, sep, sep_env, counter):
    """``cp_refine`` of an ALS result (0.13.1), keeping the input on failure."""
    from nsr_engine.separable import cp_refine

    c = sep_env.config
    t0 = time.perf_counter()
    before = result.max_error
    try:
        refined = cp_refine(G, M, result, iterations=c.cp_refine_iterations,
                            scale=_grouped_scale(tensor, sep.grouping), counter=counter,
                            **({"method": c.cp_refine_method} if c.cp_refine_method != "dense" else {}))
        if np.isfinite(refined.offset) and all(np.isfinite(A).all() for A in refined.raw):
            result = refined
        else:
            raise FloatingPointError("non-finite refined factors")
    except _NUMERIC_ERRORS as err:
        _numeric_failure(sep_env, "cp_refine", err)
    total = sep_env.counter
    total["cp_refine_calls"] = total.get("cp_refine_calls", 0) + 1
    total["cp_refine_seconds"] = total.get("cp_refine_seconds", 0.0) + time.perf_counter() - t0
    if np.isfinite(before) and np.isfinite(result.max_error):
        total["cp_refine_gain"] = total.get("cp_refine_gain", 0.0) + max(0.0, before - result.max_error)
    return result


_NUMERIC_ERRORS = (np.linalg.LinAlgError, FloatingPointError, ValueError, ZeroDivisionError,
                   OverflowError)


def _numeric_failure(sep_env, where, err):
    counter = sep_env.counter
    counter["numeric_failures"] = counter.get("numeric_failures", 0) + 1
    by = counter.setdefault("numeric_failures_by", {})
    by[where] = by.get(where, 0) + 1


def _failed_decomposition(G, M, rank):
    """Neutral factors for a failed decomposition: every rank term marked failed."""
    from nsr_engine.separable import CPResult

    values = G[M] if M is not None else G.ravel()
    offset = float(np.mean(values[np.isfinite(values)])) if np.isfinite(values).any() else 0.0
    raw = [np.ones((n, rank)) for n in G.shape]
    result = CPResult(factors=[np.array(A) for A in raw], weights=np.zeros(rank), offset=offset,
                      max_error=math.inf, rms_error=math.inf, raw=raw)
    result.normalization["failed"] = True
    return result


def _count_work(sep_env, counter, n_rows):
    total = sep_env.counter
    total["als_sweeps"] = total.get("als_sweeps", 0) + counter.get("als_sweeps", 0)
    total["als_cells"] = total.get("als_cells", 0) + counter.get("als_cells", 0)
    total["child_evaluations"] = total.get("child_evaluations", 0) + counter.get("evaluations", 0)
    total["child_points"] = total.get("child_points", 0) + counter.get("evaluations", 0) * (n_rows or 0)


@timed("child_fit")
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
    if getattr(sep_env, "throughput", None) is not None:
        # 0.13.6: the other child fits (log-root child, non-search children),
        # the ``child_fit_lp`` timer row. Diagnostics only.
        c = sep_env.counter
        c["child_fit_fits"] = c.get("child_fit_fits", 0) + 1
        c["child_fit_lp_calls"] = c.get("child_fit_lp_calls", 0) + counter.get("lp_calls", 0)
        c["child_fit_lp_seconds"] = c.get("child_fit_lp_seconds", 0.0) + counter.get("lp_seconds", 0.0)
        c["child_fit_rows"] = c.get("child_fit_rows", 0) + int(support.n or 0)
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
        except _NUMERIC_ERRORS as err:
            sep.constraints.pop((g, r), None)
            _numeric_failure(sep_env, "resolve", err)
            return
        if not (np.isfinite(result.offset) and all(np.isfinite(A).all() for A in result.raw)):
            sep.constraints.pop((g, r), None)
            _numeric_failure(sep_env, "resolve", None)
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
    if sep_env.config.vp_all:
        info.vp_slots.append(slots)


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


def _prefix_hash(prefix, child) -> str:
    return hashlib.sha1(("\x1f".join(prefix) + "\x1e" + "\x1f".join(child)).encode()).hexdigest()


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


@timed("child_search")
def _search_fit(tokens, support, values, sep_env, env, hint_offset, hints, extra=None, *,
                iterations=None, resume=None, state=None):
    """Child-search fit: (inner prediction, inner theta, loss, details).

    The loss is ``max |a * f - t|`` over the level grid, with the child's outer
    scale ``a`` free (``child_projection``; plus an offset with
    ``span_offset``): the separated layout absorbs ``a`` in ``C_r``. Each start
    gets its least-squares ``a`` (variable projection), then the SLP refines
    ``a`` and the child's constants together.

    0.13.5 (child halving): ``iterations`` overrides the SLP iterations,
    ``resume`` continues from a wrapped (scale, constants) vector instead of
    the starts, and ``state`` (a dict) receives that vector.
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
    if resume is not None:
        outer = [np.asarray(resume, dtype=np.float64)]
    if not outer:
        _count_work(sep_env, counter, n)
        return None, (), math.inf, {}
    # A cached child starts from its stored constants: a short polish suffices.
    budget = cfg.child_search_iterations
    if extra is not None and len(extra) == m:
        budget = max(1, budget // 4)
    if iterations is not None:
        budget = min(budget, iterations) if resume is None else iterations
    tp = getattr(sep_env, "throughput", None)
    warm = tp is not None and tp.child_warm_rows
    started = time.perf_counter()
    pred2, theta2, loss = absolute_minimax(wrapped, support.arrays, n, values, outer,
                                           iterations=budget, loss=cfg.child_loss,
                                           counter=counter, warm_rows=warm)
    c = sep_env.counter
    if tp is not None:
        c["child_lp_fits"] = c.get("child_lp_fits", 0) + 1
        c["child_lp_calls"] = c.get("child_lp_calls", 0) + counter.get("lp_calls", 0)
        # 0.13.6: ``child_lp_seconds`` is the time inside the step LPs (the
        # ``child_search_lp`` timer row); the whole SLP is ``child_slp_seconds``.
        c["child_lp_seconds"] = c.get("child_lp_seconds", 0.0) + counter.get("lp_seconds", 0.0)
        c["child_slp_seconds"] = c.get("child_slp_seconds", 0.0) + time.perf_counter() - started
        c["child_warm_lps"] = c.get("child_warm_lps", 0) + counter.get("warm_lps", 0)
    if state is not None and pred2 is not None:
        state["wrapped"] = np.asarray(theta2, dtype=np.float64)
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


def _select_child(fits, tokens, lengths, support, values, sep_env, env):
    """0.13.2 child selection: guard, dedupe, then a lexicographic order.

    Returns the fits (guarded and duplicate candidates get an infinite loss,
    so they are neither selected nor cached) and the provenance record.
    """
    from nsr_engine.node_cost import exported_nodes

    cfg = sep_env.config
    counter = sep_env.counter
    features = list(support.arrays)
    fits = list(fits)
    n = len(fits)
    guarded, duplicates = [], []
    if cfg.child_constant_guard > 0:
        spans = [float(np.ptp(v)) for v in support.arrays.values()] or [1.0]
        span = max(max(spans), 1e-12)
        limit = cfg.child_constant_guard * max(span, 1.0 / span)
        for k, (pred, theta, loss, detail) in enumerate(fits):
            if math.isfinite(loss) and len(theta) and np.max(np.abs(theta)) > limit:
                guarded.append(k)
                fits[k] = (pred, theta, math.inf, detail)
        counter["child_guard_binds"] = counter.get("child_guard_binds", 0) + len(guarded)
    if cfg.child_dedupe:
        kept = []
        for k, (pred, _, loss, _) in enumerate(fits):
            if pred is None or not math.isfinite(loss):
                continue
            if any(np.allclose(pred, fits[j][0], rtol=1e-9, atol=1e-12) for j in kept):
                duplicates.append(k)
                fits[k] = (pred, fits[k][1], math.inf, fits[k][3])
            else:
                kept.append(k)
        counter["child_duplicates"] = counter.get("child_duplicates", 0) + len(duplicates)
    loss = [f[2] if math.isfinite(f[2]) else math.inf for f in fits]
    keys: dict = {"loss": loss}
    if "nodes" in cfg.child_select:
        keys["nodes"] = [(exported_nodes(t, features, env.pow_domain) or math.inf)
                         if math.isfinite(loss[k]) else math.inf for k, t in enumerate(tokens)]
    if "robust" in cfg.child_select:
        keys["robust"] = [_rounded_loss(t, fits[k], support, values, env, cfg.child_round_digits)
                          if math.isfinite(loss[k]) else math.inf for k, t in enumerate(tokens)]
    pool = [k for k in range(n) if math.isfinite(loss[k])] or list(range(n))
    tol = cfg.child_select_tolerance
    for name in cfg.child_select:
        v = keys[name]
        best = min(v[k] for k in pool)
        if not math.isfinite(best):
            break
        if name == "loss":
            pool = [k for k in pool if v[k] <= best * (1 + tol) + 1e-300]
        else:
            pool = [k for k in pool if v[k] == best]
    win = min(pool, key=lambda k: (loss[k], lengths[k], k))
    by_loss = min(range(n), key=lambda k: (loss[k], lengths[k], k))
    if win != by_loss:
        counter["child_select_changed"] = counter.get("child_select_changed", 0) + 1
    record = dict(order=list(cfg.child_select), tolerance=tol, selected=win, by_loss=by_loss,
                  guarded=guarded, duplicates=duplicates,
                  **{name: [float(x) for x in keys[name]] for name in keys if name != "loss"})
    return fits, record


def _rounded_loss(tokens, fit, support, values, env, digits):
    """Max absolute error after rounding the child's constants (outer scale refit)."""
    pred, theta, loss, detail = fit
    features = list(support.arrays)
    program = compile_prefix(tokens, features=features, pow_domain=env.pow_domain)
    if program is None:
        return math.inf
    theta = np.asarray(theta, dtype=np.float64)
    rounded = np.array([float(f"{t:.{digits}g}") for t in theta]) if len(theta) else theta
    with np.errstate(all="ignore"):
        f = program.evaluate(support.arrays, rounded, support.n)
    if f is None:
        return math.inf
    f = np.broadcast_to(np.asarray(f, dtype=np.float64), (support.n,))
    if not np.isfinite(f).all():
        return math.inf
    basis = np.column_stack((np.ones(support.n), f))
    coef = np.linalg.lstsq(basis, values, rcond=None)[0]
    return float(np.max(np.abs(basis @ coef - values)))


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
                          link=link if link is not None else take(getattr(d, "link", None)),
                          size=take(getattr(d, "size", None)))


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
                                      cand=getattr(d, "cand", None), size=getattr(d, "size", None))
                copy.rows = d.rows + offset
                decisions.append(copy)
        tokens.extend(t.tokens)
        offset += size
    return Trace(tokens, decisions, torch.zeros(offset), {})
