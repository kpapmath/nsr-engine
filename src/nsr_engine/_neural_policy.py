"""Batched, depth-first prefix generation with optional learned delegation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from nsr_engine.engine import _GRUPolicy, _TokenLibrary
from nsr_engine.freeconst import count_params


@dataclass
class Decision:
    rows: torch.Tensor
    controller: bool
    parent: torch.Tensor
    argument: torch.Tensor
    budget: torch.Tensor
    mask: torch.Tensor
    action: torch.Tensor | None = None
    log_prob: torch.Tensor | None = None


@dataclass
class Trace:
    tokens: list[tuple[str, ...]]
    decisions: list[Decision]
    log_prob: torch.Tensor
    entropy: dict[str, torch.Tensor]
    extra: dict | None = None


class PrefixPolicy(nn.Module):
    """Controller operators leave controller slots. DEFER hands a whole slot
    to one shared decoder. Its state persists across completed subtrees.
    """

    def __init__(self, lib: _TokenLibrary, embed: int, hidden: int, hierarchical: bool):
        super().__init__()
        self.lib = lib
        self.hierarchical = hierarchical
        self.defer = lib.start_id
        self.decoder = _GRUPolicy(len(lib.vocab), embed, hidden)
        if hierarchical:
            self.controller = _GRUPolicy(len(lib.vocab) + 1, embed, hidden)
            self.context = nn.Linear(hidden + embed + 3, hidden)
        self.arity = lib.arity.tolist()
        self.cost = [count_params([t]) for t in lib.vocab[:-1]]

    def decoder_step(self, prev, state, upper, parent, argument, budget):
        if self.hierarchical:
            inputs = torch.cat((upper, self.decoder.embed(parent), argument[:, None], budget), 1)
            state = state + torch.tanh(self.context(inputs))
        return self.decoder.step_batch(prev, state)

    @torch.no_grad()
    def sample(self, size, max_len, max_depth, max_constants, generator):
        return self._run(size, max_len, max_depth, max_constants, generator, None)

    def replay(self, trace):
        return self._run(len(trace.tokens), None, None, None, None, trace)

    def _run(self, size, max_len, max_depth, max_constants, generator, trace):
        device = self.lib.arity.device
        start = self.lib.start_id
        names = ["decoder", "controller"] if self.hierarchical else ["decoder"]
        states = [self.decoder.init_hidden(device, size) for _ in names]
        prev = [torch.full((size,), start + k, device=device) for k in range(len(names))]
        entropy = {name: torch.zeros(size, device=device) for name in names}
        total = torch.zeros(size, device=device)
        decisions = []
        trees = [[] for _ in range(size)]
        stacks = [[(start, 0, 1, self.hierarchical)] for _ in range(size)]
        used = [0] * size

        def next_groups():
            if trace is not None:
                yield from trace.decisions
                return
            while any(stacks):
                for upper in reversed(range(len(names))):
                    ids = [i for i, stack in enumerate(stacks) if stack and stack[-1][3] == upper]
                    if not ids:
                        continue
                    parents, args, budgets, masks = [], [], [], []
                    for i in ids:
                        parent, arg, depth, _ = stacks[i][-1]
                        # Every pending slot (including this one) needs a leaf.
                        slack = max_len - len(trees[i]) - len(stacks[i])
                        free = max_constants - used[i]
                        parents.append(parent)
                        args.append(float(arg))
                        budgets.append([slack / max_len, free / max(1, max_constants)])
                        allowed = [
                            a <= slack and (not a or depth < max_depth) and c <= free
                            for a, c in zip(self.arity, self.cost)
                        ]
                        if upper:
                            # Only the decoder emits leaves. DEFER costs no tree node.
                            allowed = [ok and a > 0 for ok, a in zip(allowed, self.arity)] + [True]
                        masks.append(allowed)
                    yield Decision(
                        torch.tensor(ids, device=device), bool(upper),
                        torch.tensor(parents, device=device), torch.tensor(args, device=device),
                        torch.tensor(budgets, device=device), torch.tensor(masks, device=device),
                    )

        for group in next_groups():
            rows, level = group.rows, int(group.controller)
            if level:
                logits, hidden = self.controller.step_batch(prev[1][rows], states[1][rows])
            else:
                logits, hidden = self.decoder_step(
                    prev[0][rows], states[0][rows], states[-1][rows],
                    group.parent, group.argument, group.budget,
                )
            states[level] = states[level].index_copy(0, rows, hidden)
            logp = logits.masked_fill(~group.mask, torch.finfo(logits.dtype).min).log_softmax(1)
            probs = logp.exp()
            if trace is None:
                group.action = torch.multinomial(probs, 1, generator=generator).flatten()
                for i, action in zip(rows.tolist(), group.action.tolist()):
                    parent, arg, depth, _ = stacks[i].pop()
                    if level and action == self.defer:
                        stacks[i].append((parent, arg, depth, False))
                    else:
                        trees[i].append(self.lib.vocab[action])
                        used[i] += self.cost[action]
                        for child in reversed(range(self.arity[action])):
                            stacks[i].append((action, child, depth + 1, bool(level)))
            assert group.action is not None
            prev[level] = prev[level].index_copy(0, rows, group.action)
            chosen = logp.gather(1, group.action[:, None]).flatten()
            total = total.index_add(0, rows, chosen)
            name = names[level]
            entropy[name] = entropy[name].index_add(0, rows, -(probs * logp).sum(1))
            if trace is None:
                group.log_prob = chosen
                decisions.append(group)

        if trace is not None:
            return Trace(trace.tokens, trace.decisions, total, entropy)
        return Trace(list(map(tuple, trees)), decisions, total, entropy)
