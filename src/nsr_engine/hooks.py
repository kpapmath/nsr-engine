"""Supported extension points (new in 0.10.0).

Extending the engine used to mean monkeypatching private names
(``_eval_prefix_numpy``, ``_to_sympy_affine``, ``NSREngine._train_one_lambda``,
``_exact_eval_arrays``, ``_assemble_front``).  These three hooks replace that,
each passed to :class:`~nsr_engine.NSREngine`:

``evaluator``
    An object with ``compile(tokens) -> CompiledExpression | None``.  It takes
    over evaluation everywhere -- training rewards, exact scoring, the printed
    equation -- and its expressions may carry free constants, which the engine
    then fits.  :class:`PrefixEvaluator` is the built-in one; subclass it to
    change one operator rather than writing an evaluator from scratch.

``on_iteration(engine, iteration, batch_stats)``
    Called after every training iteration.  ``batch_stats`` holds ``lambda``,
    ``seed``, ``n_valid``, ``mean_reward``, ``max_reward``, ``pool_size``,
    ``n_const_fits`` and ``const_fit_seconds``.  For logging, early stopping
    signals and live plots; the return value is ignored.

``candidate_filter(tokens) -> bool``
    Called once per distinct token tuple in a batch before fitting or scoring.
    Returning ``False`` gives every copy reward -1 and keeps the expression
    out of the pool. Use it for rules such as "no ``log`` of ``x2``".
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from nsr_engine.freeconst import Program, compile_prefix

__all__ = ["CompiledExpression", "Evaluator", "PrefixEvaluator"]


@runtime_checkable
class CompiledExpression(Protocol):
    """What ``Evaluator.compile`` returns.

    ``n_params`` free constants, numbered in the order ``to_sympy`` consumes
    them.  ``evaluate_jac`` is optional: without it, the engine cannot fit
    free constants for this expression and uses ``theta = 1``.
    """

    n_params: int

    def evaluate(
        self,
        arrays: Mapping[str, np.ndarray],
        theta: Sequence[float] | None,
        n_rows: int,
    ) -> np.ndarray | None:
        """Prediction per row (NaN where undefined), or ``None`` if invalid."""

    def to_sympy(
        self,
        theta: Sequence[float] | None,
        leaf: Callable[[str], Any],
        sp: Any,
    ) -> Any:
        """Sympy expression; ``leaf(feature_token)`` gives each feature's symbol."""


@runtime_checkable
class Evaluator(Protocol):
    def compile(self, tokens: Sequence[str]) -> CompiledExpression | None:
        """Parse a token sequence once, or ``None`` if it is not valid."""


class PrefixEvaluator:
    """The built-in evaluator: prefix tokens, analytic Jacobians.

    ``pow_domain`` is as for :class:`~nsr_engine.NSREngine`.
    """

    def __init__(self, pow_domain: str = "abs") -> None:
        self.pow_domain = pow_domain

    def compile(self, tokens: Sequence[str]) -> Program | None:
        return compile_prefix(tokens, pow_domain=self.pow_domain)
