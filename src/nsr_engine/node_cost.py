"""Exported node costs of prefix tokens (0.13.2, node-aware budgets).

The node cap applies to the exported SymPy tree (``discovery.node_count``),
not to tokens: ``log`` exports as ``log(Abs(a) + 1e-10)``, ``expC`` as
``exp(C*a)``, ``-`` as ``a + (-1)*b``. These helpers measure what each token
costs *by running the existing export* (``Program.to_sympy`` with
``exact=True``) on a canonical instance, never from a hand-written table, and
cache the result per grammar.

* :func:`token_node_costs` -- for each token, the nodes its export adds
  around generic arguments: ``nodes(op(a, b)) - nodes(a) - nodes(b)``.
* :func:`layout_node_cost` -- the nodes of the fixed separation skeleton
  ``C0 + sum_r C_r prod_g child`` with its children counted apart, measured on
  the exported skeleton (so SymPy's flattening of the ``+``/``*`` chains is
  counted exactly).
* :func:`exported_nodes` -- the node count of a complete prefix tree, by the
  same export with generic constants.

SymPy rewrites some trees as it builds them (numbers are distributed over
sums, ``x*x`` becomes ``x**2``, ``-(a + b)`` becomes ``-a - b``), so the sum
of token costs is a projection, not always the exported count; the sampler
reports both.
"""

from __future__ import annotations

import time
from functools import lru_cache
from typing import Sequence

from nsr_engine.timers import section, timed

# Generic constant values: not 0, 1 or a simple ratio, so SymPy folds nothing
# by value. Distinct per slot.
_GENERIC = (0.7316420931, 1.3845172273, 0.4627191881, 2.1713860517, 0.9119358143, 1.7742095523)


def generic_theta(n: int) -> list:
    """The generic constants of node counting, for ``n`` slots."""
    return [_GENERIC[k % len(_GENERIC)] * (1 + 0.01 * (k // len(_GENERIC))) for k in range(n)]


def _sympy():
    from nsr_engine.discovery import require_sympy

    return require_sympy()


def _count(expr) -> int:
    sp = _sympy()
    return sum(1 for _ in sp.preorder_traversal(expr))


def _export(tokens: Sequence[str], features: Sequence[str], pow_domain: str):
    from nsr_engine.freeconst import compile_prefix

    program = compile_prefix(tuple(tokens), features=list(features), pow_domain=pow_domain)
    if program is None:
        return None
    sp = _sympy()
    theta = generic_theta(program.n_params)
    expr = program.to_sympy(theta, sp.Symbol, sp, exact=True)
    # Export re-parses the printed form; count what the parser returns. Like
    # export, refuse literals outside float64 range first: parsing them runs in
    # C code that no time limit can interrupt (raises ValueError).
    from nsr_engine.discovery import check_literals

    text = str(expr)
    check_literals(text)
    return sp.sympify(text)


@timed("nodes_sympy")
def _sympy_nodes(tokens, features, pow_domain, time_limit):
    """The 0.13.2 count: export in SymPy under a time budget; None on failure."""
    from nsr_engine.export_guard import budget, counted_timeout, log_attempt

    log_attempt("nodes", tokens)
    started = time.perf_counter()
    try:
        with counted_timeout(), budget(time_limit):
            expr = _export(tokens, features, pow_domain)
            return None if expr is None else _count(expr)
    except Exception:
        return None
    finally:
        kind = ("partial" if any(f.startswith("_q") for f in features)
                else "child" if "_p" in features else "full")
        TIMES[f"sympy_{kind}"] += time.perf_counter() - started
        FAST_STATS[f"sympy_{kind}"] += 1


def _nodes(tokens: tuple, features: tuple, pow_domain: str, time_limit: float):
    """Exported nodes: the fast count where it is known, otherwise SymPy."""
    from nsr_engine import export_guard

    source = export_guard.SOURCE["name"]
    export_guard.SOURCE["name"] = "nodes"      # 0.13.6: refusals counted by source
    try:
        return _nodes_counted(tokens, features, pow_domain, time_limit)
    finally:
        export_guard.SOURCE["name"] = source


def _nodes_counted(tokens: tuple, features: tuple, pow_domain: str, time_limit: float):
    from nsr_engine import fast_nodes
    from nsr_engine.export_guard import ExportRefused

    started = time.perf_counter()
    try:
        with section("nodes_fast"):
            fast = fast_nodes.fast_count(tokens, features, pow_domain)
    except ExportRefused:
        TIMES["fast"] += time.perf_counter() - started
        FAST_STATS["refused"] += 1
        return None
    TIMES["fast"] += time.perf_counter() - started
    if fast is not None:
        FAST_STATS["fast"] += 1
        if fast_nodes.CHECK:
            ref = _sympy_nodes(tokens, features, pow_domain, time_limit)
            if ref is not None and ref != fast:
                FAST_STATS["mismatch"] += 1
                fast_nodes.MISMATCHES.append(" ".join(tokens))
        return fast
    FAST_STATS["sympy"] += 1
    return _sympy_nodes(tokens, features, pow_domain, time_limit)


# Fast-path use (0.13.3): counts known without SymPy, counted by SymPy,
# refused by the constant pre-check, and (with NSR_FAST_NODES_CHECK=1)
# disagreements with SymPy.
from collections import Counter as _Counter  # noqa: E402

FAST_STATS: _Counter = _Counter()
TIMES: _Counter = _Counter()      # seconds in the fast count and in SymPy counts


@lru_cache(maxsize=100_000)
def _exported_nodes(tokens: tuple, features: tuple, pow_domain: str, time_limit: float, oracle=False):
    # ``oracle`` (0.13.5, fast_nodes.ORACLE) is part of the key only.
    return _nodes(tokens, features, pow_domain, time_limit)


def exported_nodes(tokens: Sequence[str], features: Sequence[str], pow_domain: str = "abs",
                   time_limit: float = 2.0) -> int | None:
    """Exported node count of a complete prefix tree (generic constants).

    ``None`` for an incomplete tree, a refused export, or when SymPy exceeds
    ``time_limit`` seconds (as export itself would). 0.13.3: counted without
    SymPy where :mod:`nsr_engine.fast_nodes` knows the exported size (the same
    number), and cached by token tuple (bounded LRU).
    """
    from nsr_engine import fast_nodes

    return _exported_nodes(tuple(tokens), tuple(features), pow_domain, float(time_limit),
                           *((True,) if fast_nodes.ORACLE else ()))


@lru_cache(maxsize=64)
def _token_costs(vocab: tuple, arity: tuple, pow_domain: str) -> tuple:
    args = ("_a", "_b")
    costs = []
    for token, a in zip(vocab, arity):
        if a == 0:
            # A leaf: a feature exports as a symbol, C as a Float.
            leaf = token if token == "C" else "_a"
            expr = _export((leaf,), args, pow_domain)
            costs.append(_count(expr) if expr is not None else 1)
            continue
        expr = _export((token,) + args[:a], args, pow_domain)
        costs.append(max(1, _count(expr) - a) if expr is not None else 1)
    return tuple(costs)


def token_node_costs(vocab: Sequence[str], arity: Sequence[int], pow_domain: str = "abs") -> list[int]:
    """Per-token exported node cost in this grammar (cached per grammar)."""
    return list(_token_costs(tuple(vocab), tuple(int(a) for a in arity), pow_domain))


@lru_cache(maxsize=64)
def _context_costs(vocab: tuple, arity: tuple, pow_domain: str) -> dict:
    """``(parent, arg) -> per-token cost`` of a token as argument ``arg`` of ``parent``.

    Measured on the export: ``parent`` with that argument replaced by the
    token over fresh symbols, against ``parent`` with a plain symbol there.
    This captures SymPy's flattening (``a + (b + c)`` is one ``Add``) and
    local rewrites such as ``exp(log(.))``.
    """
    free = [f"_s{k}" for k in range(6)]
    root = _token_costs(vocab, arity, pow_domain)
    table = {}
    for p, (parent, pa) in enumerate(zip(vocab, arity)):
        if pa == 0:
            continue
        for arg in range(pa):
            row = []
            others = [free[4], free[5]]
            base_tokens = [parent] + [others[k] if k != arg else free[3] for k in range(pa)]
            base = _export(base_tokens, free, pow_domain)
            for t, (token, ta) in enumerate(zip(vocab, arity)):
                if base is None:
                    row.append(root[t])
                    continue
                inner = [token] if ta == 0 and token == "C" else (
                    [free[0]] if ta == 0 else [token] + free[:ta])
                tokens = [parent]
                for k in range(pa):
                    tokens += inner if k == arg else [others[k]]
                try:
                    expr = _export(tokens, free, pow_domain)
                except Exception:
                    expr = None
                if expr is None:
                    row.append(root[t])
                    continue
                # nodes(with) = nodes(base) - 1 + cost + arity(token)
                row.append(max(0, _count(expr) - _count(base) + 1 - ta))
            table[(p, arg)] = tuple(row)
    return table


class NodeCosts:
    """Exported node costs of tokens in context, for one grammar (cached)."""

    def __init__(self, vocab: Sequence[str], arity: Sequence[int], pow_domain: str = "abs"):
        key = (tuple(vocab), tuple(int(a) for a in arity), pow_domain)
        self.root = _token_costs(*key)
        self.context = _context_costs(*key)
        self.min_leaf = min((c for c, a in zip(self.root, key[1]) if a == 0), default=1)
        self._arity = key[1]
        self._leaf: dict = {}

    def leaf(self, parent: int | None = None, arg: int = 0) -> int:
        """Cheapest leaf as argument ``arg`` of ``parent``: the node need of an open slot."""
        key = (parent, arg)
        value = self._leaf.get(key)
        if value is None:
            value = min((self.cost(t, parent, arg) for t, a in enumerate(self._arity) if a == 0),
                        default=self.min_leaf)
            self._leaf[key] = value
        return value

    def cost(self, token: int, parent: int | None = None, arg: int = 0) -> int:
        """Cost of ``token`` placed as argument ``arg`` of ``parent`` (None: a root)."""
        if parent is None:
            return self.root[token]
        row = self.context.get((parent, arg))
        return self.root[token] if row is None else row[token]

    def project(self, tokens: Sequence[int], arity: Sequence[int],
                variable: Sequence[bool] | None = None) -> int:
        """Projected exported nodes of a complete prefix tree of token ids.

        With ``variable`` (per token: is it a feature), a subtree without any
        feature counts as one node, as export folds it into one number.
        """
        def walk(pos, parent, arg):
            t = tokens[pos]
            own = self.cost(t, parent, arg)
            nxt, total, has_var = pos + 1, own, bool(variable[t]) if variable is not None else True
            for k in range(arity[t]):
                nxt, sub, var = walk(nxt, t, k)
                total += sub
                has_var = has_var or var
            if variable is not None and not has_var:
                total = 1
            return nxt, total, has_var

        return walk(0, None, 0)[1]


def _skeleton(rank: int, groups: int, child: int | None = None, child_tokens: Sequence[str] = ()):
    """Prefix tokens of the separation skeleton; children are placeholders,
    except child ``child`` (if given), which is ``child_tokens``."""
    from nsr_engine._guided_policy import separation_layout

    tokens, k = [], 0
    for item in separation_layout(rank, groups):
        if item[0] == "tok":
            tokens.append(item[1])
        else:
            tokens += list(child_tokens) if k == child else [f"_c{k}"]
            k += 1
    return tokens


def _wrapped(parent, arg, parent_arity, inner):
    if parent is None:
        return list(inner)
    out = [parent]
    for k in range(parent_arity):
        out += list(inner) if k == arg else ["_p"]
    return out


@lru_cache(maxsize=512)
def layout_node_cost(rank: int, groups: int, parent: str | None = None, arg: int = 0,
                     parent_arity: int = 0, pow_domain: str = "abs") -> int:
    """Nodes of the separation skeleton, children excluded, as exported inside
    ``parent`` (argument ``arg``; ``None``: at the root).

    ``nodes(P(skeleton)) - nodes(P(s)) + 1 - children``: SymPy's flattening of
    the ``+``/``*`` chains and rewrites with the parent (``exp(C0 + S)``
    exports as ``e**C0 * exp(S)``) are counted as exported.
    """
    n = rank * groups
    names = [f"_c{k}" for k in range(n)] + ["_p", "_s"]
    skel = _export(_wrapped(parent, arg, parent_arity, _skeleton(rank, groups)), names, pow_domain)
    base = _export(_wrapped(parent, arg, parent_arity, ["_s"]), names, pow_domain)
    if skel is None or base is None:
        skel = _export(_skeleton(rank, groups), names, pow_domain)
        return _count(skel) - n
    return _count(skel) - _count(base) + 1 - n


@lru_cache(maxsize=50_000)
def child_node_cost(rank: int, groups: int, child: int, tokens: tuple, features: tuple,
                    parent: str | None = None, arg: int = 0, parent_arity: int = 0,
                    pow_domain: str = "abs") -> int | None:
    """Exact exported nodes a complete child adds inside its separation.

    The skeleton is exported with this child in place (the others are
    placeholders) and compared with the skeleton alone, so rewrites across the
    boundary (a rank coefficient distributed into a child sum) are counted.
    ``None`` if the export fails.
    """
    names = tuple(features) + tuple(f"_c{k}" for k in range(rank * groups)) + ("_p",)
    full = _nodes(tuple(_wrapped(parent, arg, parent_arity, _skeleton(rank, groups, child, tokens))),
                  names, pow_domain, 1.0)
    empty = _nodes(tuple(_wrapped(parent, arg, parent_arity, _skeleton(rank, groups))), names,
                   pow_domain, 1.0)
    if full is None or empty is None:
        return None
    return full - empty + 1


def partial_nodes(tokens: tuple, features: tuple, pow_domain: str = "abs") -> int | None:
    """See :func:`_partial_nodes` (cached by tokens, and by the 0.13.5 oracle mode)."""
    from nsr_engine import fast_nodes

    return _partial_nodes(tuple(tokens), tuple(features), pow_domain,
                          *((True,) if fast_nodes.ORACLE else ()))


@lru_cache(maxsize=50_000)
def _partial_nodes(tokens: tuple, features: tuple, pow_domain: str = "abs", oracle=False) -> int | None:
    """Exact exported nodes of a partial tree whose open slots are placeholders.

    ``tokens`` is a complete prefix tree in which every slot still to be
    sampled is a placeholder token ``_q<k>`` (a fresh symbol, one node). The
    result is the exported count minus the placeholders: the exact cost of
    everything sampled so far, including SymPy's rewrites across the parts
    already built. ``None`` if the export fails or exceeds one second.
    """
    holes = [t for t in tokens if t.startswith("_q")]
    count = _nodes(tuple(tokens), tuple(features) + tuple(holes), pow_domain, 1.0)
    return None if count is None else count - len(holes)
