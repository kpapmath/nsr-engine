"""Exported node counts without SymPy, where they can be known (0.13.3).

``node_cost.exported_nodes`` counts the nodes of a tree's exact export: the
tree is built in SymPy (``Program.to_sympy``), printed, re-parsed and its
preorder traversal counted. SymPy rewrites as it builds (numbers distributed
over sums, like terms and equal bases combined, signs pulled out of ``Abs``
and odd functions), so the count is not a sum of per-token costs.

:func:`fast_count` mirrors those automatic rewrites on plain tuples for the
operators the relative-discovery grammars use (``+ - * / pow``, ``exp log sin
cos sqrt square cube reciprocal neg abs``, ``powC expC``, constants and
features) and returns the same count, or ``None`` where the tree contains a
construct whose exported size it cannot know without SymPy. Those constructs
are:

* a sum whose sign SymPy decides by its internal term ordering
  (``could_extract_minus_sign`` on a tie of positive and negative terms)
  where the two choices export to different sizes, or any such sum inside an
  ``Abs`` argument below its top level;
* ``Abs`` of ``exp``, powers with symbolic exponents of nonnegative bases,
  and other rules that introduce ``re``/``im``;
* numeric coincidences (a floating-point sum or product that is exactly zero
  or one) and products of powers with numeric bases;
* unsupported operators, and ``pow_domain="positive"``.

The caller falls back to the SymPy count there. Agreement with SymPy is
checked by a property test on policy-sampled trees
(``tests/test_robustness.py``); with ``NSR_FAST_NODES_CHECK=1`` every fast
count is also compared with SymPy at run time and mismatches are counted.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Sequence


class _Unknown(Exception):
    """The exported size depends on something this model does not know."""


# -- expressions: tuples -----------------------------------------------------------------
# ('n', 'q', Fraction) exact number, ('n', 'f', float) Float, ('s', name) symbol,
# ('+', args), ('*', args) (at most one number, the coefficient), ('^', base, exp),
# ('f', name, arg) for exp, log, sin, cos, abs. Args are sorted, so equal
# expressions are equal tuples.

E = ("E",)  # the base of exp in Mul's power gathering


def _q(v) -> tuple:
    return ("n", "q", Fraction(v))


def _f(v: float) -> tuple:
    if not math.isfinite(v):
        raise _Unknown("nonfinite")
    return ("n", "f", float(v))


ONE = _q(1)
ZERO = _q(0)
NEG1 = _q(-1)


def _is_num(e) -> bool:
    return e[0] == "n"


def _val(e):
    return e[2]


def _num(v, exact: bool) -> tuple:
    return _q(v) if exact else _f(float(v))


def _nadd(a, b) -> tuple:
    exact = a[1] == "q" and b[1] == "q"
    v = a[2] + b[2] if exact else float(a[2]) + float(b[2])
    if not exact and (v == 0 or abs(v) <= 1e-12 * max(abs(float(a[2])), abs(float(b[2])))):
        raise _Unknown("float_cancellation")
    return _num(v, exact)


def _nmul(a, b) -> tuple:
    exact = a[1] == "q" and b[1] == "q"
    v = a[2] * b[2] if exact else float(a[2]) * float(b[2])
    if not exact and v == 0:
        raise _Unknown("float_zero")
    return _num(v, exact)


def _key(e):
    return repr(e)


def count(e) -> int:
    tag = e[0]
    if tag in ("n", "s"):
        return 1
    if tag in ("+", "*"):
        return 1 + sum(count(a) for a in e[1])
    if tag == "^":
        return 1 + count(e[1]) + count(e[2])
    return 1 + count(e[2])


def _is_abs(e) -> bool:
    return e[0] == "f" and e[1] == "abs"


def _is_exp(e) -> bool:
    return e[0] == "f" and e[1] == "exp"


def _is_log(e) -> bool:
    return e[0] == "f" and e[1] == "log"


def _int(e) -> bool:
    return _is_num(e) and e[1] == "q" and e[2].denominator == 1


# -- assumptions (what SymPy can prove about our forms; complex symbols) -------------------

def _real(e) -> bool:
    tag = e[0]
    if tag == "n":
        return True
    if tag == "s":
        return False
    if tag in ("+", "*"):
        return all(_real(a) for a in e[1])
    if tag == "^":
        # Extended-real: a pole (0**negative) is complex infinity, not real.
        b, x = e[1], e[2]
        if _positive(b) and _real(x):
            return True
        nonneg_exp = _is_num(x) and float(x[2]) >= 0
        if _real(b) and _int(x) and nonneg_exp:
            return True
        if _nonneg(b) and nonneg_exp:
            return True
        return False
    name = e[1]
    if name in ("abs", "re"):
        return True
    if name in ("exp", "sin", "cos"):
        return _real(e[2])
    if name == "log":
        return _positive(e[2])
    return False


def _nonneg(e) -> bool:
    tag = e[0]
    if tag == "n":
        return float(e[2]) >= 0
    if tag == "s":
        return False
    if tag == "+":
        return all(_nonneg(a) for a in e[1])
    if tag == "*":
        return all(_nonneg(a) for a in e[1])
    if tag == "^":
        b, x = e[1], e[2]
        if _positive(b) and _real(x):
            return True
        nonneg_exp = _is_num(x) and float(x[2]) >= 0
        if _nonneg(b) and nonneg_exp:
            return True
        if _real(b) and _int(x) and x[2] % 2 == 0 and nonneg_exp:
            return True
        return False
    name = e[1]
    if name == "abs":
        return True
    if name == "exp":
        return _real(e[2])
    if name == "log":
        return _positive(e[2]) and _nonneg(ADD(e[2], NEG1))
    return False


def _positive(e) -> bool:
    tag = e[0]
    if tag == "n":
        return float(e[2]) > 0
    if tag == "+":
        return all(_nonneg(a) for a in e[1]) and any(_positive(a) for a in e[1])
    if tag == "*":
        return all(_positive(a) for a in e[1])
    if tag == "^":
        return _positive(e[1]) and _real(e[2])
    if tag == "f" and e[1] == "exp":
        return _real(e[2])
    return False


# -- sign extraction -------------------------------------------------------------------

def _neg_term(t) -> bool:
    if _is_num(t):
        return float(t[2]) < 0
    if t[0] == "*":
        c = t[1][0]
        return _is_num(c) and float(c[2]) < 0
    return False


def _extracts(add) -> bool | None:
    """``could_extract_minus_sign`` of a sum, or None on a tie (term order decides)."""
    neg = sum(1 for t in add[1] if _neg_term(t))
    pos = len(add[1]) - neg
    if pos > neg:
        return False
    if neg > pos:
        return True
    return None


# 0.13.5: an exact oracle for the ties above. ``could_extract_minus_sign`` of
# a sum with as many negative as positive terms is decided by SymPy's
# canonical order of the sum and its negation; instead of sending the whole
# tree to SymPy, only that sum is built (from its tuple form, which is the
# evaluated expression) and asked. Off unless ``ORACLE`` is set (by
# ``throughput.node_oracle``), so earlier runs count exactly as before.
ORACLE = False
ORACLE_STATS = {"calls": 0, "cached": 0}
_ORACLE_CACHE: dict = {}


def _to_sympy(e, sp):
    tag = e[0]
    if tag == "n":
        return sp.Rational(e[2].numerator, e[2].denominator) if e[1] == "q" else sp.Float(e[2], 17)
    if tag == "s":
        return sp.Symbol(e[1])
    if tag == "E":
        return sp.E
    if tag == "+":
        return sp.Add(*[_to_sympy(a, sp) for a in e[1]])
    if tag == "*":
        return sp.Mul(*[_to_sympy(a, sp) for a in e[1]])
    if tag == "^":
        return sp.Pow(_to_sympy(e[1], sp), _to_sympy(e[2], sp))
    fn = {"exp": sp.exp, "log": sp.log, "sin": sp.sin, "cos": sp.cos, "abs": sp.Abs, "re": sp.re}[e[1]]
    return fn(_to_sympy(e[2], sp))


def _oracle(e) -> bool:
    """SymPy's ``could_extract_minus_sign`` of the expression ``e`` (exact)."""
    key = _key(e)
    hit = _ORACLE_CACHE.get(key)
    if hit is not None:
        ORACLE_STATS["cached"] += 1
        return hit
    import sympy as sp

    ORACLE_STATS["calls"] += 1
    try:
        value = bool(_to_sympy(e, sp).could_extract_minus_sign())
    except Exception as exc:  # noqa: BLE001 -- anything unexpected: leave it to SymPy
        raise _Unknown("oracle") from exc
    if len(_ORACLE_CACHE) > 200_000:
        _ORACLE_CACHE.clear()
    _ORACLE_CACHE[key] = value
    return value


def _decided(add) -> bool | None:
    """``_extracts``, with ties decided by the oracle when it is on."""
    ext = _extracts(add)
    if ext is None and ORACLE:
        return _oracle(add)
    return ext


def _extracts_any(e) -> bool | None:
    if e[0] == "+":
        return _decided(e)
    if e[0] == "*":
        c = e[1][0]
        return _is_num(c) and float(c[2]) < 0
    if _is_num(e):
        return float(e[2]) < 0
    return False


def _canonical_sign(e, keep_count: bool = True):
    """For a tie: the two signs must export to the same size; pick one deterministically."""
    n = NEG(e)
    if keep_count and count(n) != count(e):
        raise _Unknown("sign_tie")
    return min(e, n, key=_key)


def _inner_adds_safe(e, top=True) -> None:
    """SymPy's ``signsimp`` (in ``Abs``) flips every sum below the top that could
    extract a minus sign; refuse if any could (ties included)."""
    tag = e[0]
    if tag in ("n", "s"):
        return
    if tag == "+":
        if not top and _decided(e) is not False:
            raise _Unknown("abs_inner_sign")
        for a in e[1]:
            _inner_adds_safe(a, False)
        return
    if tag == "*":
        for a in e[1]:
            _inner_adds_safe(a, False)
        return
    if tag == "^":
        _inner_adds_safe(e[1], False)
        _inner_adds_safe(e[2], False)
        return
    # The argument of abs/cos (and sin) is already sign-normalized by SymPy.
    arg = e[2]
    if e[1] in ("abs", "cos", "sin") and arg[0] == "+":
        for a in arg[1]:
            _inner_adds_safe(a, False)
        return
    _inner_adds_safe(arg, False)


# -- builders mirroring SymPy's automatic evaluation ----------------------------------------

def _split_coeff(t):
    """(coefficient, rest) as Add.flatten collects like terms."""
    if t[0] == "*" and _is_num(t[1][0]):
        rest = t[1][1:]
        return t[1][0], rest[0] if len(rest) == 1 else ("*", rest)
    return ONE, t


def ADD(*terms):
    flat = []
    for t in terms:
        flat.extend(t[1] if t[0] == "+" else (t,))
    coeff = None
    collected: dict = {}
    order = []
    for t in flat:
        if _is_num(t):
            coeff = t if coeff is None else _nadd(coeff, t)
            continue
        c, rest = _split_coeff(t)
        if rest in collected:
            collected[rest] = _nadd(collected[rest], c)
        else:
            collected[rest] = c
            order.append(rest)
    seq = []
    for rest in order:
        c = collected[rest]
        if _val(c) == 0:
            if c[1] == "f":
                raise _Unknown("float_zero")
            continue
        if c == ONE:
            seq.append(rest)
        elif rest[0] == "*":
            seq.append(("*", (c,) + rest[1]))
        else:
            seq.append(MUL(c, rest))
    if coeff is not None and _val(coeff) != 0:
        seq.append(coeff)
    elif coeff is not None and coeff[1] == "f" and not seq:
        raise _Unknown("float_zero")
    if not seq:
        return ZERO
    if len(seq) == 1:
        return seq[0]
    return ("+", tuple(sorted(seq, key=_key)))


def _base_exp(f):
    if f[0] == "^":
        return f[1], f[2]
    if _is_exp(f):
        return E, f[2]
    return f, ONE


def _coeff_mul(x):
    """``as_coeff_Mul`` of an exponent: (number, term)."""
    if _is_num(x):
        return x, ONE
    if x[0] == "*" and _is_num(x[1][0]):
        rest = x[1][1:]
        return x[1][0], rest[0] if len(rest) == 1 else ("*", rest)
    return ONE, x


def MUL(*factors):
    coeff = ONE
    powers = []
    for f in factors:
        for g in (f[1] if f[0] == "*" else (f,)):
            if _is_num(g):
                coeff = _nmul(coeff, g)
            else:
                powers.append(g)
    if _val(coeff) == 0:
        if coeff[1] == "f":
            raise _Unknown("float_zero")
        return ZERO
    # Gather exponents of common bases (Mul.flatten): same base and same term.
    gathered: dict = {}
    order = []
    numeric_bases = 0
    for g in powers:
        b, x = _base_exp(g)
        if b is not E and _is_num(b):
            numeric_bases += 1
        c, term = _coeff_mul(x)
        key = (b, term)
        if key in gathered:
            gathered[key] = _nadd(gathered[key], c)
        else:
            gathered[key] = c
            order.append(key)
    if numeric_bases and (numeric_bases > 1 or coeff != ONE):
        raise _Unknown("numeric_base_power")
    bases = [b for b, _ in order]
    if len(set(bases)) != len(bases):
        # A base with several exponent terms: SymPy keeps them apart, but
        # combined with numbers pulled out of exp/log (and 1/exp) the printed
        # size differs by a node in corners; leave it to SymPy (0.13.3: tried
        # and measured, one disagreement in 7,200 trees).
        raise _Unknown("repeated_base")
    out = []
    for (b, term) in order:
        c = gathered[(b, term)]
        x = c if term == ONE else MUL(c, term)
        if _is_num(x) and _val(x) == 0:
            if x[1] == "f":
                raise _Unknown("float_zero")
            continue
        g = EXP(x) if b is E else POW(b, x)
        for h in (g[1] if g[0] == "*" else (g,)):
            if _is_num(h):
                coeff = _nmul(coeff, h)
            else:
                out.append(h)
    if _val(coeff) == 0:
        raise _Unknown("float_zero")
    if len(out) == 1 and out[0][0] == "+" and coeff != ONE:
        # 2*(a + b) -> 2*a + 2*b
        return ADD(*[MUL(coeff, t) for t in out[0][1]])
    if coeff == ONE:
        if not out:
            return ONE
        if len(out) == 1:
            return out[0]
        return ("*", tuple(sorted(out, key=_key)))
    if not out:
        return coeff
    return ("*", (coeff,) + tuple(sorted(out, key=_key)))


def NEG(e):
    return MUL(NEG1, e)


def POW(b, x):
    if _is_num(x):
        if x == ZERO:
            return ONE
        if x == ONE:
            return b
        if x[1] == "f" and float(x[2]) in (0.0, 1.0):
            raise _Unknown("float_exponent")
    if _is_num(b):
        if b == ONE:
            return ONE
        if not _is_num(x):
            if _val(b) == 1 or float(b[2]) <= 0:
                raise _Unknown("numeric_base")
            return ("^", b, x)
        bv, xv = b[2], x[2]
        if b[1] == "q" and x[1] == "q" and xv.denominator != 1:
            raise _Unknown("exact_root")
        if b[1] == "q" and x[1] == "q" and xv.denominator == 1:
            if bv == 0 and xv < 0:
                raise _Unknown("pole")
            return _q(bv ** int(xv))
        if float(bv) < 0 and not (x[1] == "q" and xv.denominator == 1):
            raise _Unknown("complex_power")
        if float(bv) == 0:
            raise _Unknown("zero_power")
        v = float(bv) ** float(xv)
        return _f(v)
    if not _is_num(x):
        if b[0] in ("^", "*") or _is_exp(b):
            raise _Unknown("symbolic_power")
        return ("^", b, x)
    if b[0] == "^":
        bb, ee = b[1], b[2]
        if _int(x):
            return POW(bb, MUL(ee, x))
        if _nonneg(bb) and _is_num(ee):
            return POW(bb, MUL(ee, x))
        raise _Unknown("power_of_power")
    if _is_exp(b):
        if _int(x) or _real(b[2]):
            # exp(z)**c = exp(c*z) for integer c, or for any c when z is real.
            return EXP(MUL(b[2], x))
        return ("^", b, x)
    if b[0] == "*":
        parts = b[1]
        if _int(x):
            return MUL(*[POW(f, x) for f in parts])
        nonneg = [_nonneg(f) for f in parts]
        if all(nonneg):
            return MUL(*[POW(f, x) for f in parts])
        if not any(nonneg) and not _is_num(parts[0]):
            return ("^", b, x)
        raise _Unknown("power_of_product")
    if b[0] == "f" and b[1] == "abs" and x[1] == "q" and x[2].denominator == 1 and _real(b[2]):
        # Abs._eval_power: |a|**even = a**even, |a|**odd = a**(odd-1)*|a| (odd != -1).
        n = int(x[2])
        if n % 2 == 0:
            return POW(b[2], x)
        if n != -1:
            return MUL(POW(b[2], _q(n - 1)), b)
    return ("^", b, x)


def _numer_denom(e):
    """(numerator has symbols, denominator) of ``as_numer_denom`` for the forms we build."""
    factors = e[1] if e[0] == "*" else (e,)
    num_sym = False
    den = []
    for f in factors:
        if _is_num(f):
            if f[1] == "q" and f[2].denominator != 1:
                den.append(_q(f[2].denominator))
            continue
        b, x = _base_exp(f)
        neg = (_is_num(x) and float(x[2]) < 0) or (x[0] == "*" and _is_num(x[1][0])
                                                   and float(x[1][0][2]) < 0)
        if neg and b is not E and b[0] == "+" and _sum_denominator(b):
            # as_numer_denom combines the sum's fractions: the numerator of
            # (a + 1/b)**-1 is b**1, which has symbols.
            num_sym = True
        elif neg:
            den.append(EXP(NEG(x)) if b is E else POW(b, NEG(x)))
        else:
            num_sym = True
    return num_sym, den


def _sum_denominator(add) -> bool:
    """Whether a sum's ``as_numer_denom`` has a symbolic denominator."""
    found = False
    for t in add[1]:
        for f in (t[1] if t[0] == "*" else (t,)):
            if _is_num(f):
                if f[1] == "q" and f[2].denominator != 1:
                    raise _Unknown("rational_sum_denominator")
                continue
            b, x = _base_exp(f)
            c, _ = _coeff_mul(x)
            if float(c[2]) < 0:
                found = True
    return found


def ABS(a):
    if _is_num(a):
        return _num(abs(a[2]), a[1] == "q")
    if _is_exp(a):
        # Abs(exp(z)) = exp(re(z)); for real z that is exp(z) itself.
        return a if _real(a[2]) else EXP(RE(a[2]))
    # signsimp: sums below the top that could flip are refused; the top flips.
    _inner_adds_safe(a)
    if a[0] == "+":
        ext = _decided(a)
        if ext is None:
            a = _canonical_sign(a)
        elif ext:
            return ABS(NEG(a))
    num_sym, den = _numer_denom(a)
    if den and not num_sym:
        # Abs(n/d) with a number n and symbols only in d: Abs(n)/Abs(d).
        n = ONE
        for f in (a[1] if a[0] == "*" else (a,)):
            if _is_num(f):
                n = _nmul(n, _q(f[2].numerator) if f[1] == "q" else f)
        d = MUL(*den)
        return MUL(ABS(n), POW(ABS(d), NEG1))
    if a[0] == "*":
        known, unk = [], []
        for t in a[1]:
            if t[0] == "^" and _int(t[2]) and t[2][2] < 0:
                bnew = ABS(t[1])
                if _is_abs(bnew):
                    unk.append(t)
                else:
                    known.append(POW(bnew, t[2]))
            else:
                tnew = ABS(t)
                if _is_abs(tnew):
                    unk.append(t)
                else:
                    known.append(tnew)
        k = MUL(*known) if known else ONE
        if not unk:
            return k
        inner = unk[0] if len(unk) == 1 else MUL(*unk)
        if inner[0] == "*" and _is_num(inner[1][0]):
            raise _Unknown("abs_coefficient")
        return MUL(k, ("f", "abs", inner))
    if a[0] == "^":
        b, x = a[1], a[2]
        if _real(b):
            if not _is_num(x):
                raise _Unknown("abs_symbolic_power")
            if _int(x):
                if x[2] % 2 == 0:
                    return a
                return POW(ABS(b), x)
            if _nonneg(b):
                return a
            raise _Unknown("abs_power")
    if _nonneg(a):
        return a
    return ("f", "abs", a)


def RE(z):
    """``re(z)`` as SymPy evaluates it, for z linear in complex symbols with real factors.

    re(c*x) = c*re(x) and re(a + b) = re(a) + re(b) with real parts left as
    they are; products of two complex factors, powers and functions of complex
    arguments expand context-dependently (``as_real_imag``), so they fall back.
    """
    if _real(z):
        return z
    tag = z[0]
    if tag == "s":
        return ("f", "re", z)
    if tag == "*":
        complex_ = [f for f in z[1] if not _real(f)]
        if len(complex_) == 1 and complex_[0][0] == "s":
            return MUL(*[f for f in z[1] if _real(f)], ("f", "re", complex_[0]))
        raise _Unknown("re_product")
    if tag == "+":
        return ADD(*[RE(t) for t in z[1]])
    raise _Unknown("re_form")


def EXP(a):
    if _is_num(a):
        if a[1] == "q":
            raise _Unknown("exact_argument")
        return _f(math.exp(float(a[2])))
    if _is_log(a):
        return a[2]
    if a[0] == "*":
        c, term = _coeff_mul(a)
        if _is_log(term):
            return POW(term[2], c)
        if term[0] == "*" and any(_is_log(f) for f in term[1]):
            return ("f", "exp", a)
        return ("f", "exp", a)
    if a[0] == "+":
        out, rest = [], []
        for t in a[1]:
            if _is_num(t) and t[1] == "q":
                rest.append(t)  # exp(x + 1) stays: exp(1) does not evaluate
            elif _is_num(t):
                out.append(_f(math.exp(float(t[2]))))
            elif _is_log(t):
                out.append(t[2])
            elif t[0] == "*" and _is_log(_coeff_mul(t)[1]):
                c, term = _coeff_mul(t)
                out.append(POW(term[2], c))
            else:
                rest.append(t)
        if out:
            if not rest:
                raise _Unknown("exp_all_out")
            inner = rest[0] if len(rest) == 1 else ("+", tuple(sorted(rest, key=_key)))
            # exp.eval: Mul(*out) * exp(Add(*rest), evaluate=False); the
            # pulled-out factors multiply first (a number distributes over a
            # sum there), then the remaining exp.
            return MUL(MUL(*out), ("f", "exp", inner))
        return ("f", "exp", a)
    return ("f", "exp", a)


def LOG(a):
    if _is_num(a):
        if a[1] == "q" or float(a[2]) <= 0:
            raise _Unknown("log_domain")
        return _f(math.log(float(a[2])))
    if _is_exp(a) or (a[0] == "^" and _is_num(a[1])):
        raise _Unknown("log_exp")
    return ("f", "log", a)


def _odd_even(name, a, odd):
    fn = math.sin if odd else math.cos
    if _is_num(a):
        if a[1] == "q":
            raise _Unknown("exact_argument")
        return _f(fn(float(a[2])))
    ext = _extracts_any(a)
    if ext is None:
        if odd:
            raise _Unknown("sin_sign_tie")
        a = _canonical_sign(a)
    elif ext:
        inner = ("f", name, NEG(a))
        return NEG(inner) if odd else inner
    if a[0] == "+":
        for t in a[1]:
            _no_pi(t)
    return ("f", name, a)


def _no_pi(t):
    return None


def SIN(a):
    return _odd_even("sin", a, True)


def COS(a):
    return _odd_even("cos", a, False)


EPS = _f(1e-10)


# -- printing and re-parsing ---------------------------------------------------------------
# Export prints the expression and parses it back. Parsing re-evaluates the
# printed form bottom-up; the one place where the printed order matters is a
# product: its numerator prints the coefficient first, then factors by
# sort_key class, and Python parses left to right, so ``c*(a + b)*f`` is
# parsed as ``(c*(a + b))*f`` and the coefficient is distributed.

_CLASS_ADD = (3, 1)


def _sort_class(f):
    b = f[1] if f[0] == "^" else f
    tag = b[0]
    if tag == "n":
        return (1, 0)
    if tag == "s":
        return (2, 0)
    if tag == "*":
        return (3, 0)
    if tag == "+":
        return (3, 1)
    if tag == "f":
        return (4, {"exp": 10, "log": 11, "sin": 20, "cos": 21}.get(b[1], 10000))
    raise _Unknown("sort_class")


def _denominator(f) -> bool:
    if f[0] != "^":
        return False
    c, _ = _coeff_mul(f[2])
    return float(c[2]) < 0


def _parse_product(lead, items, negative=False):
    """Left-to-right parse of ``[sign]lead*f1*f2*...`` with ``items`` in print order.

    ``lead`` is the printed number (or None); ``items`` are first-build factors.
    The printer orders them by sort class, so the only order-dependent step,
    ``number*(a + b)`` (distributed), is decided by the lowest-class factor.
    """
    parsed = [reparse(f) for f in items]
    head, others = None, parsed
    if (lead is not None or negative) and items:
        classes = [_sort_class(f) for f in items]
        low = min(classes)
        first = [k for k, cl in enumerate(classes) if cl == low]
        if len(first) > 1 and low == _CLASS_ADD:
            raise _Unknown("print_order")
        k0 = first[0]
        head, others = parsed[k0], parsed[:k0] + parsed[k0 + 1:]
    if lead is not None:
        start = NEG(lead) if negative else lead
        acc = start if head is None else MUL(start, head)
    elif negative:
        acc = NEG(head) if head is not None else NEG1
    else:
        acc = ONE
    for f in others:
        acc = MUL(acc, f)
    return acc


def _reparse_mul(e):
    factors = e[1]
    coeff = factors[0] if _is_num(factors[0]) else ONE
    rest = factors[1:] if _is_num(factors[0]) else factors
    negative = float(coeff[2]) < 0
    c = _num(abs(coeff[2]), coeff[1] == "q")
    numer = [f for f in rest if not _denominator(f)]
    denom = [_flip(f) for f in rest if _denominator(f)]
    lead = q = None
    if c[1] == "q":
        if c[2].numerator != 1:
            lead = _q(c[2].numerator)
        if c[2].denominator != 1:
            q = _q(c[2].denominator)
    else:
        lead = c
    acc = _parse_product(lead, numer, negative)
    if q is not None or denom:
        if q is None and len(denom) == 1:
            d = reparse(denom[0])
        else:
            d = _parse_product(q, denom)
        acc = MUL(acc, POW(d, NEG1))
    return acc


def _mul_left(items):
    acc = items[0]
    for f in items[1:]:
        acc = MUL(acc, f)
    return acc


def _flip(f):
    """The printed denominator item of a factor with a negative exponent."""
    b, x = f[1], f[2]
    nx = NEG(x)
    return b if nx == ONE else ("^", b, nx)


def reparse(e):
    tag = e[0]
    if tag in ("n", "s"):
        return e
    if tag == "*":
        return _reparse_mul(e)
    if tag == "+":
        parts = []
        for t in e[1]:
            r = reparse(t)
            if _neg_term(t) and not _is_num(t):
                alt = NEG(reparse(NEG(t)))
                if alt != r:
                    raise _Unknown("print_order_sign")
            parts.append(r)
        return ADD(*parts)
    if tag == "^":
        return POW(reparse(e[1]), reparse(e[2]))
    if e[1] == "abs":
        return ABS(reparse(e[2]))
    if e[1] == "exp":
        return EXP(reparse(e[2]))
    if e[1] == "log":
        return LOG(reparse(e[2]))
    if e[1] == "sin":
        return SIN(reparse(e[2]))
    return COS(reparse(e[2]))


def build(program, theta, exact=True):
    """The tuple form of ``program.to_sympy(theta, Symbol, sp, exact=True)``."""
    from nsr_engine.export_guard import fold_constants

    if program.pow_domain != "abs" or not exact:
        raise _Unknown("domain")
    values = fold_constants(program.root, theta, exact, program.pow_domain)

    def rec(node):
        v = values.get(id(node))
        if v is not None:
            return _f(v)
        k = node.kind
        if k == "feat":
            return ("s", node.op)
        if k == "un":
            a = rec(node.children[0])
            op = node.op
            if op == "square":
                return POW(a, _q(2))
            if op == "cube":
                return POW(a, _q(3))
            if op == "abs":
                return ABS(a)
            if op == "neg":
                return NEG(a)
            if op == "sqrt":
                return POW(ABS(a), _q(Fraction(1, 2)))
            if op == "reciprocal":
                return POW(a, NEG1)
            if op == "log":
                return LOG(ADD(ABS(a), EPS))
            if op == "exp":
                return EXP(a)
            if op == "sin":
                return SIN(a)
            if op == "cos":
                return COS(a)
            raise _Unknown(f"op_{op}")
        if k == "punary":
            a = rec(node.children[0])
            c = _f(float(theta[node.slot]))
            return POW(ABS(a), c) if node.op == "powC" else EXP(MUL(c, a))
        l, r = rec(node.children[0]), rec(node.children[1])
        op = node.op
        if op == "+":
            return ADD(l, r)
        if op == "-":
            return ADD(l, NEG(r))
        if op == "*":
            return MUL(l, r)
        if op == "/":
            return MUL(l, POW(r, NEG1))
        return POW(ABS(l), r)

    return rec(program.root)


def fast_count(tokens: Sequence[str], features: Sequence[str], pow_domain: str = "abs",
               theta: Sequence[float] | None = None):
    """Exported node count of a complete prefix tree, or ``None`` if unknown here.

    ``theta`` defaults to ``node_cost``'s generic constants. Raises
    ``ExportRefused`` exactly where the export would refuse a constant subtree.
    """
    from nsr_engine.freeconst import compile_prefix

    program = compile_prefix(tuple(tokens), features=list(features), pow_domain=pow_domain)
    if program is None:
        return None
    if theta is None:
        from nsr_engine.node_cost import generic_theta

        theta = generic_theta(program.n_params)
    try:
        return count(reparse(build(program, theta)))
    except (_Unknown, RecursionError, OverflowError, ZeroDivisionError):
        return None


def fast_reason(tokens: Sequence[str], features: Sequence[str], pow_domain: str = "abs"):
    """The construct that sends this tree to SymPy (diagnostics), or None."""
    from nsr_engine.freeconst import compile_prefix
    from nsr_engine.node_cost import generic_theta

    program = compile_prefix(tuple(tokens), features=list(features), pow_domain=pow_domain)
    if program is None:
        return "incomplete"
    try:
        reparse(build(program, generic_theta(program.n_params)))
    except _Unknown as exc:
        return str(exc)
    except Exception as exc:  # noqa: BLE001
        return type(exc).__name__
    return None


# NSR_FAST_NODES_CHECK=1: compare every fast count with SymPy and record
# disagreements (node_cost.FAST_STATS["mismatch"], MISMATCHES).
import os as _os  # noqa: E402

CHECK = _os.environ.get("NSR_FAST_NODES_CHECK", "") not in ("", "0")
MISMATCHES: list = []
