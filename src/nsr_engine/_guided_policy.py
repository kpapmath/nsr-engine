"""PrefixPolicy with optional dataset context, domain masks, per-sample depth
limits and learned numerical decomposition.

With every option off it samples exactly what :class:`PrefixPolicy` samples
(same parameters, same random stream, same masks), which the tests check.

Decomposition: at a controller slot whose target ``t`` is defined (the root,
with ``t = y``, or the second child of an earlier decomposition) the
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


@dataclass
class GuidedDecision(Decision):
    cond: torch.Tensor | None = None          # (B, N_COND)
    cond_features: torch.Tensor | None = None  # (B, n_features)


@dataclass
class SampleInfo:
    """Per-sample numeric side information produced while sampling."""

    decompositions: list = field(default_factory=list)
    theta_hints: dict = field(default_factory=dict)
    domain_masked: int = 0
    domain_unavoidable: int = 0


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


def _aux_fit(tokens, env: Environment, target: np.ndarray):
    """Fit a child's constants to a signed target with a stable scaled loss.

    Returns (prediction or None, theta). The loss is
    ``(g - t) / (|t| + s)`` with ``s`` the median magnitude of ``t``, which is
    finite for zero and negative targets.
    """
    from scipy.optimize import least_squares

    from nsr_engine.progressive import scaled_starts

    program = compile_prefix(tokens, features=list(env.arrays), pow_domain=env.pow_domain)
    if program is None:
        return None, ()
    n = env.n
    s = float(np.median(np.abs(target))) or 1.0
    weight = 1.0 / (np.abs(target) + s)
    extra = env.stats.extra if env.stats is not None else {}

    def predict(theta):
        extra["decomposition_evaluations"] = extra.get("decomposition_evaluations", 0) + 1
        with np.errstate(all="ignore"):
            out = program.evaluate(env.arrays, theta, n)
        if out is None or not np.isfinite(out).all():
            return None
        return np.broadcast_to(out, (n,)).astype(np.float64)

    m = program.n_params
    if not m:
        return predict(np.zeros(0)), ()
    starts = [np.ones(m)] + scaled_starts(program, env.arrays, np.abs(target) + s)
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


class GuidedPolicy(PrefixPolicy):
    def __init__(self, lib, embed, hidden, hierarchical, *, context_width=None,
                 n_features=0, feature_tokens=True, decomposition=None, binary_ops=()):
        super().__init__(lib, embed, hidden, hierarchical)
        v_out = len(lib.vocab) - 1
        # Derived from the current vocabulary, so keep these out of checkpoints.
        feature_ids = torch.nonzero(lib.feature_mask, as_tuple=True)[0]
        self.register_buffer("feature_ids", feature_ids, persistent=False)
        self.decomp_actions = []
        if decomposition is not None and hierarchical:
            ops = [op for op in decomposition.operators if op in binary_ops]
            self.decomp_actions = [(op, s) for op in ops for s in decomposition.splits]
            if self.decomp_actions:
                from nsr_engine.engine import _GRUPolicy

                # Larger controller: tokens, DEFER, decompositions, then its start.
                self.controller = _GRUPolicy(len(lib.vocab) + 1 + len(self.decomp_actions),
                                             embed, hidden)
                self.cond_controller = nn.Linear(N_COND, hidden)
                self.cond_decoder = nn.Linear(N_COND, hidden)
                self.cond_feature = nn.Parameter(torch.zeros(1))
        self.controller_start = (len(lib.vocab) + len(self.decomp_actions)) if hierarchical else None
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
            if cond is not None and self.decomp_actions:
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
        if cond is not None and self.decomp_actions:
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
        if cond_features is not None and self.decomp_actions and len(self.feature_ids):
            logits = logits.index_add(1, self.feature_ids,
                                      self.cond_feature * cond_features)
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
        if trace is None:
            trees = [[] for _ in range(size)]
            # Slot: parent, argument, depth, level, regions, condition id, target id.
            rooted = bool(self.decomp_actions) and env is not None and env.y is not None
            stacks = [[(start, 0, 1, self.hierarchical, (), None, 0 if rooted else None)]
                      for _ in range(size)]
            used = [0] * size
            infos = [SampleInfo() for _ in range(size)]
            targets = [[env.y] if env is not None and env.y is not None else [] for _ in range(size)]
            conds = [[] for _ in range(size)]
            regions = [{} for _ in range(size)]
            builders = None
            if env is not None and env.domain_masks:
                builders = [Builder(env.arrays, env.n, env.arity, env.pow_domain) for _ in range(size)]
            depth_limits = (env.depth_limits if env is not None and env.depth_limits is not None
                            else [max_depth] * size)
            pending_decomp = [{} for _ in range(size)]  # second-slot key -> decomposition

        def slack_of(i, slot_regions):
            slack = max_len - len(trees[i]) - len(stacks[i])
            for r in slot_regions:
                pending = sum(1 for entry in stacks[i] if r in entry[4])
                slack = min(slack, regions[i][r] - len(trees[i]) - pending)
            return slack

        def resolve_second(i):
            """Derive the target of a second child the first time it is reached."""
            entry = stacks[i][-1]
            key = id(entry)
            item = pending_decomp[i].pop(key, None)
            if item is None:
                return
            op, parent_target, first_start, cond_slot, target_slot = item
            tokens = trees[i][first_start:]
            info = infos[i]
            g, theta = _aux_fit(tokens, env, parent_target)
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
            vector = _summary_vector(child, parent_target, env.z)
            conds[i][cond_slot] = vector
            targets[i][target_slot] = child
            info.decompositions.append(dict(op=op, first=tuple(tokens), defined=child is not None))

        def next_groups():
            if trace is not None:
                yield from trace.decisions
                return
            while any(stacks):
                for upper in reversed(range(len(names))):
                    ids = [i for i, stack in enumerate(stacks) if stack and stack[-1][3] == upper]
                    if not ids:
                        continue
                    if env is not None and self.decomp_actions:
                        for i in ids:
                            resolve_second(i)
                    parents, args, budgets, masks, cvec, cfeat = [], [], [], [], [], []
                    for i in ids:
                        parent, arg, depth, _, slot_regions, cond_id, target_id = stacks[i][-1]
                        slack = slack_of(i, slot_regions)
                        free = max_constants - used[i]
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
                        if upper:
                            allowed = [ok and a > 0 for ok, a in zip(allowed, self.arity)] + [True]
                            if self.decomp_actions:
                                target = None if target_id is None else targets[i][target_id]
                                for op, _ in self.decomp_actions:
                                    ok = bool(target is not None and slack >= 2 and depth < limit
                                              and (op != "/" or (np.abs(target) > 1e-9).all()))
                                    allowed.append(ok)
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
                        if self.decomp_actions:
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
                    if self.decomp_actions:
                        group.cond = torch.tensor(np.array(cvec), dtype=torch.float32)
                        group.cond_features = torch.tensor(np.array(cfeat), dtype=torch.float32)
                    yield group

        for group in next_groups():
            rows, level = group.rows, int(group.controller)
            cond = getattr(group, "cond", None)
            cond_features = getattr(group, "cond_features", None)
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
                else:
                    picks = [defer if level else self.lib.token_to_id[forced[i][len(trees[i])]]
                             for i in rows.tolist()]
                    group.action = torch.tensor(picks, dtype=torch.long)
                    if not group.mask.gather(1, group.action[:, None]).all():
                        raise ValueError("forced token is not allowed by the grammar masks")
                for i, action in zip(rows.tolist(), group.action.tolist()):
                    parent, arg, depth, _, slot_regions, cond_id, target_id = stacks[i].pop()
                    if level and action == defer:
                        stacks[i].append((parent, arg, depth, False, slot_regions, cond_id, None))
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
                        second = (token, 1, depth + 1, True, slot_regions, len(conds[i]) - 1,
                                  len(targets[i]) - 1)
                        first = (token, 0, depth + 1, True, slot_regions + (region,), cond_id, None)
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
                            stacks[i].append((action, child, depth + 1, bool(level), slot_regions,
                                              cond_id, None))
            assert group.action is not None
            ctrl_action = group.action
            prev[level] = prev[level].index_copy(0, rows, ctrl_action)
            chosen = logp.gather(1, group.action[:, None]).flatten()
            total = total.index_add(0, rows, chosen)
            name = names[level]
            entropy[name] = entropy[name].index_add(0, rows, -(probs * logp).sum(1))
            if trace is None:
                group.log_prob = chosen
                decisions.append(group)

        if trace is not None:
            return Trace(trace.tokens, trace.decisions, total, entropy)
        if env is not None:
            env.infos = infos
        return Trace(list(map(tuple, trees)), decisions, total, entropy)


def subset(trace: Trace, keep: list[int]) -> Trace:
    """Trace of the samples ``keep``, rows renumbered, decisions and masks intact."""
    index = {old: new for new, old in enumerate(keep)}
    decisions = []
    for d in trace.decisions:
        rows = d.rows.tolist()
        pick = [k for k, r in enumerate(rows) if r in index]
        if not pick:
            continue
        sel = torch.tensor(pick, dtype=torch.long)
        fields = dict(
            rows=torch.tensor([index[rows[k]] for k in pick], dtype=torch.long),
            controller=d.controller, parent=d.parent[sel], argument=d.argument[sel],
            budget=d.budget[sel], mask=d.mask[sel], action=d.action[sel],
            log_prob=d.log_prob[sel].clone(),
        )
        cond = getattr(d, "cond", None)
        if cond is not None:
            decisions.append(GuidedDecision(**fields, cond=cond[sel],
                                            cond_features=d.cond_features[sel]))
        else:
            decisions.append(GuidedDecision(**fields))
    tokens = [trace.tokens[k] for k in keep]
    return Trace(tokens, decisions, torch.zeros(len(keep)), {})


def merge(traces: list[Trace]) -> Trace:
    decisions, tokens, offset = [], [], 0
    for t in traces:
        for d in t.decisions:
            copy = GuidedDecision(**{k: getattr(d, k) for k in Decision.__dataclass_fields__},
                                  cond=getattr(d, "cond", None),
                                  cond_features=getattr(d, "cond_features", None))
            copy.rows = d.rows + offset
            decisions.append(copy)
        tokens.extend(t.tokens)
        offset += len(t.tokens)
    return Trace(tokens, decisions, torch.zeros(offset), {})
