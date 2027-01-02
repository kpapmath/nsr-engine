"""The one place that decides ``sys.path`` order for this experiment.

Every module here imports this first.  It exists because the ordering is not
merely a convenience -- it is load-bearing, and getting it wrong fails in a way
that is easy to miss.

This directory ships a ``selection.py`` that **deliberately shadows**
``library_comparison/selection.py``, so that the three reused runners
(``runner_pysr_scaled``, ``runner_operon``, ``runner_gplearn``) resolve their
``from selection import select_and_score`` to the scorer that knows about this
experiment's wider metric panel.  For that to work this directory must come
*first* on ``sys.path``.

The obvious idiom is wrong::

    for p in (here, libcmp, parent):
        if p not in sys.path:
            sys.path.insert(0, p)

Two ways it fails.  Successive ``insert(0, ...)`` calls *reverse* the order, so
that loop leaves ``parent`` first and ``here`` third.  And the ``not in``
guard means that if a caller has already put ``library_comparison`` on the path
-- a test, a REPL, ``calibrate_ts`` -- this directory is never moved ahead of it
and the narrower scorer wins silently, producing a CSV with half its columns
empty rather than an error.

:func:`setup` therefore *removes and re-inserts*, so the order is the same
whatever the caller did first.

``test_ts_comparison.test_runners_use_the_ts_scorer`` asserts the outcome rather
than the mechanism, so this stays honest if the mechanism ever changes.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIBCMP = HERE.parent / "library_comparison"
BENCH = HERE.parent
SRC = HERE.parents[1] / "src"


def setup() -> None:
    """Put this directory first, then library_comparison, then benchmarks/.

    Idempotent, and correct regardless of what the caller already placed on the
    path -- entries are removed before being re-inserted.
    """
    # Inserted in reverse priority order, because each insert(0) pushes the
    # previous one down.
    for p in (str(SRC), str(BENCH), str(LIBCMP), str(HERE)):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


setup()
