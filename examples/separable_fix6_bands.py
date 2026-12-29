"""0.13.6 Stage 5.1: why the 0.4-0.6 x max_nodes front band is empty.

    python examples/separable_fix6_bands.py --out FILE.json [--seed 6201] [--batches 30] [--kind planted]

On the real-sized fixture with a planted 60-node target (``max_nodes=100``),
for the band ``[0.4, 0.6] x max_nodes``:

* *sampled*: unique structures whose node projection was in the band, and
  those whose exported size (generic constants or fitted) was in the band;
* *refused by the budget*: structures refused for ``node_cap`` and the node
  budget's mask/bind counters (per decision);
* *under-fitted*: for every exported band structure, its training error after
  the search's own fit (snapshot before the final polish), after the final
  polish, and after the final polish's last stage applied to it offline
  (``progressive.stage_iterations[-1]`` steps on all fitting rows);
* the planted formula's own training error and how many band structures beat
  it (its rank), and whether any band structure reaches it on clean labels
  (``RECOVERY`` relative error: the planted structure was sampled).

Development data only: never part of a registered analysis.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("SYMPY_CACHE_SIZE", "20000")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nsr_engine import NSREngine, guided, run_state  # noqa: E402
import separable_fix6_fixture as fixture  # noqa: E402
from separable_arms import scores, split  # noqa: E402

RECOVERY = 1e-4
BAND = (0.4, 0.6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=6201)
    parser.add_argument("--batches", type=int, default=30)
    parser.add_argument("--kind", default="planted", choices=("planted", "two_cap"))
    parser.add_argument("--set", default="{}")
    parser.add_argument("--offline", type=int, default=400, help="most band structures polished offline")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = fixture.dataset(args.seed, cap=60, kind=args.kind)
    train = split(len(data["y"]), args.seed)[0]
    X = pd.DataFrame(data["X"][train], columns=["x0", "x1", "x2"])
    y, clean = data["y"][train], data["clean"][train]
    projected = {}
    original_record = guided._record_nodes

    def record(engine, entry, proj, exported):
        projected[entry.key] = (proj, exported)
        original_record(engine, entry, proj, exported)

    guided._record_nodes = record
    snapshot, captured = {}, {}
    original_promote = guided.promote

    def promote(ctx, chosen, *a, **k):
        if not ctx.searching and not snapshot:
            entries = sys._getframe(1).f_locals.get("entries") or []
            for x in entries:
                if x.point is not None:
                    snapshot[x.key] = (float(x.point.score), int(x.point.complexity))
        return original_promote(ctx, chosen, *a, **k)

    guided.promote = promote
    keep = guided._front_by_size

    def remember(engine, config, points, entries):
        frame = sys._getframe(1)
        captured.update(ctx=frame.f_locals["ctx"], cache=frame.f_locals["cache"], config=config)
        return keep(engine, config, points, entries)

    guided._front_by_size = remember
    config = fixture.config("r135", data["description"],
                            run=dict(collapse_window=10, collapse_rate=0.02, max_collapse_restarts=3),
                            **json.loads(args.set))
    model = NSREngine(**fixture.options(args.seed, args.batches), neural_config=config)
    t0 = time.perf_counter()
    front = model.fit(X, y)
    wall = time.perf_counter() - t0
    max_nodes = model.max_nodes
    lo, hi = BAND[0] * max_nodes, BAND[1] * max_nodes
    stats = model.discovery_stats_
    ctx, cache = captured["ctx"], captured["cache"]
    in_band = lambda n: n is not None and lo <= n <= hi  # noqa: E731
    sampled_proj = sum(in_band(p) for p, _ in projected.values())
    exported_band = sum(in_band(e) for _, e in projected.values())
    band = [x for x in cache.values() if x.point is not None and in_band(x.point.complexity)]
    front_band = [p for p in front.points if in_band(p.complexity)]
    # The planted formula's own error (true constants) on the fitting rows.
    import sympy as sp

    from separable_fix2_generators import _sympy_text

    desc = data["description"]
    terms = [f"({lam * desc['scale']!r}) * " + " * ".join(
        f"({_sympy_text(f['tokens'], f['theta'], f['variable'])})" for f in fac)
        for lam, fac in zip(desc["lambdas"], desc["factors"])]
    planted_expr = sp.sympify(f"exp(({desc['c0']!r}) + " + " + ".join(terms) + ")",
                              locals={c: sp.Symbol(c) for c in X.columns})
    planted = scores(planted_expr, X, y)
    p = captured["config"].progressive
    rows = []
    t1 = time.perf_counter()
    order = sorted(band, key=lambda x: x.point.score)[: args.offline]
    for x in order:
        before = snapshot.get(x.key, (None, None))[0]
        after_final = float(x.point.score)
        try:
            guided.promote = original_promote
            original_promote(ctx, [x], p.stage_iterations[-1], len(p.stage_iterations), full=True)
            offline = float(x.point.score) if x.point is not None else None
        except Exception as exc:  # reported
            offline = f"{type(exc).__name__}: {exc}"
        c = scores(x.point.sympy_expr, X, clean) if x.point is not None else None
        rows.append(dict(nodes=int(x.point.complexity) if x.point is not None else None,
                         projected=projected.get(x.key, (None, None))[0], search=before,
                         after_final=after_final, offline=offline,
                         clean=None if c is None else c["max_abs_relative"]))
    offline_seconds = time.perf_counter() - t1
    errors = [r["offline"] for r in rows if isinstance(r["offline"], float)]
    planted_error = None if planted is None else planted["max_abs_relative"]
    sc = stats.get("separation_counters", {})
    out = dict(
        args=vars(args), wall=wall, offline_seconds=offline_seconds, max_nodes=max_nodes, band=[lo, hi],
        planted_nodes=data["description"].get("planted_nodes"), planted_train_error=planted_error,
        sampled_projected_in_band=sampled_proj, exported_in_band=exported_band, structures=len(projected),
        cache_band=len(band), front_band=len(front_band),
        node_cap=(stats.get("nodes") or {}).get("node_cap"),
        refused=stats.get("refused"), rejections=stats.get("rejections"),
        budget_counters={k: v for k, v in sc.items() if k.startswith(("node_", "min_room"))},
        band_best=dict(search=min((r["search"] for r in rows if r["search"] is not None), default=None),
                       final=min((r["after_final"] for r in rows), default=None),
                       offline=min(errors, default=None)),
        planted_rank=(None if planted_error is None else sum(e < planted_error for e in errors)),
        recovered_in_band=sum(r["clean"] is not None and r["clean"] <= RECOVERY for r in rows),
        front_by_size=stats.get("front_by_size"), rows=rows,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(run_state._plain(out), indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "front_by_size")}, default=str))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
