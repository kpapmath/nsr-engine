"""Render a discovered expression in a form you can compare against the target.

Every method returns its formula with fitted constants at full precision, which
makes structural comparison almost impossible by eye. NSR's best `product` fit
is stored as::

    1.339869083801*(0.863163524456643*x0 - 0.00144114614779566)
                   *(0.864604911799371*x1 + 0.007320695333757) + 6.9246e-5

which is ``x0*x1`` wearing a disguise. ``canonical`` expands it, drops additive
terms that are numerically negligible against the leading one, and rounds the
survivors to a few significant figures, giving ``1.0*x0*x1 + 0.00847*x0``.

**This is a display transform only.** Every R2, RMSE and complexity reported
anywhere is computed from the raw expression, never from the cleaned one. The
cleaning can hide a term that genuinely contributes a little accuracy, which is
exactly why it is confined to the formula table.
"""

from __future__ import annotations

import sympy as sp

# An additive term is dropped when its coefficient is below this fraction of the
# largest term's. 2e-3 removes the numerical dust that fitted constants leave
# behind while keeping anything that could plausibly matter at the noise levels
# used here (the smallest is 1%).
PRUNE_REL = 2e-3
SIG_FIGS = 3


def _magnitude(term) -> float:
    """|leading coefficient| of one additive term; inf if it has none."""
    try:
        return abs(float(term.as_coeff_Mul()[0]))
    except (TypeError, ValueError):
        return float("inf")


def canonical(text: str, *, sig: int = SIG_FIGS, prune_rel: float = PRUNE_REL):
    """Cleaned sympy expression for display, or ``None`` if unparseable.

    ``text`` may be truncated (the CSV stores a bounded prefix), in which case
    parsing fails and ``None`` comes back -- callers fall back to the raw text.
    """
    if not text or not isinstance(text, str):
        return None
    try:
        expr = sp.sympify(text, locals={"Abs": sp.Abs})
    except Exception:
        return None
    try:
        expr = sp.expand(expr)
    except Exception:
        pass

    if expr.is_Add:
        terms = list(expr.args)
        finite = [_magnitude(t) for t in terms if _magnitude(t) != float("inf")]
        biggest = max(finite) if finite else 1.0
        kept = [t for t in terms
                if _magnitude(t) == float("inf") or _magnitude(t) >= prune_rel * biggest]
        if kept:
            expr = sp.Add(*kept)

    try:
        expr = expr.xreplace(
            {n: sp.Float(f"{float(n):.{sig}g}") for n in expr.atoms(sp.Float)}
        )
    except Exception:
        pass
    return expr


def pretty(text: str, *, max_chars: int = 90, **kw) -> str:
    """One-line display string for a table cell."""
    expr = canonical(text, **kw)
    out = str(expr) if expr is not None else (text or "")
    out = " ".join(out.split())
    return out if len(out) <= max_chars else out[: max_chars - 1] + "…"


def matches_target(text: str, target: str, *, atol: float = 5e-2) -> bool | None:
    """Whether the cleaned formula is structurally the target.

    Compares the *difference* after cleaning: if every remaining coefficient is
    within ``atol`` of the target's, the shapes agree. Returns ``None`` when
    either side cannot be parsed. This is a readability aid for the formula
    table, never a scoring criterion -- recovery is judged by test R2.
    """
    got = canonical(text)
    if got is None:
        return None
    try:
        want = sp.sympify(target.replace("|", ""), locals={"Abs": sp.Abs})
    except Exception:
        return None
    try:
        diff = sp.expand(sp.simplify(got - want))
        if diff == 0:
            return True
        consts = [abs(float(c)) for c in diff.atoms(sp.Float)] or [0.0]
        return bool(diff.free_symbols == set() or max(consts) <= atol)
    except Exception:
        return None
