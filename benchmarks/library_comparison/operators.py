"""One lean operator vocabulary, rendered into each library's own naming.

Every method in this comparison searches the *same* function set: the binary
ops ``+ - * /``, the engine's default unary set ``square/abs/log`` (see
``runners._DEFAULT_UNARY``), plus whatever single extra unary each target needs
(``Equation.extra_unary`` -- ``sin``, ``exp`` or ``sqrt``).

No distractor operators are added.  This is a library-vs-library capability
comparison, not the policy-vs-random comparison that
``run_nsr_beats_random.py`` runs, so the search space is kept as small as each
target allows and every library is given exactly the same vocabulary.

The one asymmetry that cannot be removed: PySINDy does not *search* over
operators at all, it regresses onto a fixed basis.  ``pysindy_library_spec``
therefore renders the vocabulary as an explicit feature library; see
``runner_pysindy`` for what that implies for interpreting its results.
"""

from __future__ import annotations

# Mirrors runners._DEFAULT_UNARY -- kept as a literal rather than imported so
# this module stays usable from the isolated PySINDy interpreter, which cannot
# import runners.py (it pulls in nsr_engine, hence torch).
DEFAULT_UNARY: tuple[str, ...] = ("square", "abs", "log")

BINARY_OPS: tuple[str, ...] = ("+", "-", "*", "/")


def lean_unary(extra_unary: tuple[str, ...] = ()) -> tuple[str, ...]:
    """The unary vocabulary for one equation: defaults + its own extras."""
    return tuple(dict.fromkeys(DEFAULT_UNARY + tuple(extra_unary)))


# --- NSR -------------------------------------------------------------------
def nsr_unary_ops(extra_unary: tuple[str, ...] = ()) -> tuple[str, ...]:
    """``unary_ops=`` for NSREngine.  Names already match the engine's menu."""
    return lean_unary(extra_unary)


# --- PySR ------------------------------------------------------------------
_PYSR_UNARY = {
    "square": "square", "abs": "abs", "log": "log",
    "sin": "sin", "exp": "exp", "sqrt": "sqrt",
}


def pysr_operators(extra_unary: tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
    """``(binary_operators, unary_operators)`` for PySRRegressor."""
    return list(BINARY_OPS), [_PYSR_UNARY[u] for u in lean_unary(extra_unary)]


# --- Operon ----------------------------------------------------------------
# Operon needs 'constant,variable' as terminals; 'add,sub,mul,div' are the
# binaries.  Every unary in our vocabulary has a native Operon NodeType (see
# pyoperon/sklearn.py __init_primitive_config), so the mapping is 1:1.
_OPERON_UNARY = {
    "square": "square", "abs": "abs", "log": "log",
    "sin": "sin", "exp": "exp", "sqrt": "sqrt",
}


def operon_allowed_symbols(extra_unary: tuple[str, ...] = ()) -> str:
    """``allowed_symbols=`` for pyoperon's SymbolicRegressor."""
    base = ["add", "sub", "mul", "div", "constant", "variable"]
    return ",".join(base + [_OPERON_UNARY[u] for u in lean_unary(extra_unary)])


# --- PySINDy ---------------------------------------------------------------
# PySINDy has no operator search: the vocabulary becomes an explicit basis.
#   * ``square`` and all products are supplied by PolynomialLibrary(degree=3);
#   * ``abs``/``log`` and the per-equation extra become CustomLibrary entries;
#   * a tensor product of the two supplies mixed terms such as ``x1*exp(x0)``,
#     without which ``damped_product`` would be unreachable by construction.
# ``log``/``sqrt`` are wrapped in ``Abs`` so the basis stays finite on the
# symmetric sampling domains -- the same guard the engine applies.
PYSINDY_CUSTOM: tuple[str, ...] = ("abs", "log")

PYSINDY_POLY_DEGREE = 3


def pysindy_function_specs(extra_unary: tuple[str, ...] = ()) -> list[str]:
    """Names of the CustomLibrary entries for one equation, in a fixed order.

    Returned as plain strings so this can cross the subprocess boundary into
    the isolated PySINDy interpreter; ``_pysindy_child`` turns them into the
    actual callables and printers.
    """
    return list(dict.fromkeys(PYSINDY_CUSTOM + tuple(extra_unary)))


# --- gplearn ---------------------------------------------------------------
# gplearn ships `add,sub,mul,div,sqrt,log,abs,neg,inv,max,min,sin,cos,tan`; it
# has no `square` or `exp`, so `runner_gplearn` supplies those two via
# `make_function`. Names below are what `function_set` accepts, with the two
# custom ones passed through by name for the runner to substitute.
#
# Note that gplearn's `div`, `log`, `sqrt` and `inv` are *protected* closures,
# not the plain mathematical operations -- see `runner_gplearn._GPLEARN_SYMPY`,
# which mirrors each one exactly so a program's sympy form predicts what
# gplearn's own `predict` predicts.
_GPLEARN_UNARY = {
    "square": "square",   # custom (make_function)
    "abs": "abs",
    "log": "log",         # protected: 0.0 where |x| <= 0.001
    "sin": "sin",
    "exp": "exp",         # custom (make_function)
    "sqrt": "sqrt",       # protected: sqrt(|x|)
}


def gplearn_function_names(extra_unary: tuple[str, ...] = ()) -> list[str]:
    """``function_set`` names for gplearn, binaries first."""
    return ["add", "sub", "mul", "div"] + [
        _GPLEARN_UNARY[u] for u in lean_unary(extra_unary)
    ]
