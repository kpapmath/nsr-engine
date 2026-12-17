"""Optional synthetic pretraining of the context-conditioned policy (stage 5).

Disabled by default and never imported by a fit unless
``ContextConfig.pretrained`` names a checkpoint. Tasks are random valid
prefix trees with random constants, evaluated on random numerical domains;
only tasks with strictly positive finite targets are kept. Train and
evaluation tasks are separated by the canonical structure fingerprint, so
no evaluation structure is ever trained on. The objective is supervised
imitation of the generating prefix given the data (the controller delegates
every slot), which is how transferable priors are learned. A single fit
cannot learn them: it adapts the policy to one data set only.

Run ``python -m nsr_engine.pretrain --smoke --output ckpt.pt``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from nsr_engine._structure import canonical
from nsr_engine.dataset_encoder import summarize
from nsr_engine.freeconst import FREE_CONST_TOKEN, compile_prefix


def random_prefix(rng, binary, unary, features, max_len, max_depth, leaf_bias=0.35):
    """Grow a random valid prefix tree within the length and depth limits."""
    tokens: list[str] = []
    pending = [1]  # depths of open slots

    while pending:
        depth = pending.pop()
        slack = max_len - len(tokens) - len(pending) - 1
        choices = []
        if depth < max_depth and slack >= 2 and binary:
            choices.append("binary")
        if depth < max_depth and slack >= 1 and unary:
            choices.append("unary")
        if not choices or rng.random() < leaf_bias * depth / 2:
            tokens.append(FREE_CONST_TOKEN if rng.random() < 0.3 else str(rng.choice(features)))
            continue
        kind = rng.choice(choices)
        if kind == "binary":
            tokens.append(str(rng.choice(binary)))
            pending += [depth + 1, depth + 1]
        else:
            tokens.append(str(rng.choice(unary)))
            pending.append(depth + 1)
    return tuple(tokens)


def make_task(rng, binary, unary, n_features, rows, max_len, max_depth, tries=200):
    features = [f"x{i}" for i in range(n_features)]
    arity = {op: 2 for op in binary} | {op: 1 for op in unary}
    for _ in range(tries):
        tokens = random_prefix(rng, binary, unary, features, max_len, max_depth)
        if not any(t in features for t in tokens):
            continue
        program = compile_prefix(tokens, features=features)
        centre = rng.choice([0.0, 1.0, 5.0]) * 10 ** rng.uniform(-1, 1)
        width = 10 ** rng.uniform(-1, 1)
        X = rng.uniform(centre - width, centre + width, (rows, n_features))
        theta = rng.choice([-1, 1], program.n_params) * 10 ** rng.uniform(-1, 1, program.n_params)
        arrays = dict(zip(features, X.T))
        with np.errstate(all="ignore"):
            y = program.evaluate(arrays, theta, rows)
        if y is None:
            continue
        y = np.broadcast_to(y, (rows,))
        if np.isfinite(y).all() and (y > 0).all() and y.max() / y.min() > 1.05:
            return dict(tokens=tokens, X=X, y=np.array(y), theta=theta.tolist(),
                        structure=canonical(tokens, arity))
    return None


def is_eval(structure: str, fraction: float = 0.2) -> bool:
    digest = int(hashlib.sha256(structure.encode()).hexdigest()[:8], 16)
    return digest % 1000 < fraction * 1000


def _policy(binary, unary, n_features, embed, hidden, width, context, seed):
    from nsr_engine.engine import _make_library
    from nsr_engine._guided_policy import GuidedPolicy

    features = [f"x{i}" for i in range(n_features)]
    lib = _make_library(features, tuple(binary), tuple(unary), (FREE_CONST_TOKEN,), torch.device("cpu"))
    torch.manual_seed(seed)
    return GuidedPolicy(lib, embed, hidden, True, context_width=width if context else None,
                        n_features=n_features), lib


def nll(policy, task, max_len):
    if policy.encoder is not None:
        policy.summary = summarize(task["X"], task["y"], max_rows=128, seed=0)
    n_const = sum(1 for t in task["tokens"] if t == FREE_CONST_TOKEN)
    trace = policy.sample(1, max_len, max_len, n_const, None, forced=[task["tokens"]])
    return -policy.replay(trace).log_prob.mean()


def pretrain(*, binary=("+", "-", "*", "/"), unary=("exp", "square"), n_features=2,
             rows=64, max_len=9, max_depth=4, steps=200, eval_tasks=40, embed=12, hidden=32,
             width=16, lr=3e-3, seed=0, context=True, log=print):
    rng = np.random.default_rng(seed)
    policy, _ = _policy(binary, unary, n_features, embed, hidden, width, context, seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    evaluation, train_structures, eval_structures = [], set(), set()
    while len(evaluation) < eval_tasks:
        task = make_task(rng, binary, unary, n_features, rows, max_len, max_depth)
        if task and is_eval(task["structure"]):
            evaluation.append(task)
            eval_structures.add(task["structure"])
    history = []
    started = time.perf_counter()
    for step in range(steps):
        task = None
        while task is None or is_eval(task["structure"]):
            task = make_task(rng, binary, unary, n_features, rows, max_len, max_depth)
        train_structures.add(task["structure"])
        loss = nll(policy, task, max_len + 2)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        history.append(float(loss))
        if log and (step + 1) % max(1, steps // 5) == 0:
            log(f"step {step + 1} train nll {np.mean(history[-20:]):.3f}")
    with torch.no_grad():
        eval_nll = float(np.mean([float(nll(policy, t, max_len + 2)) for t in evaluation]))
    assert not train_structures & eval_structures
    report = dict(seed=seed, steps=steps, context=context, n_features=n_features,
                  binary=list(binary), unary=list(unary), max_len=max_len, max_depth=max_depth,
                  rows=rows, train_structures=len(train_structures),
                  eval_structures=len(eval_structures), eval_nll=eval_nll,
                  final_train_nll=float(np.mean(history[-20:])), seconds=time.perf_counter() - started,
                  split="sha256(canonical structure) mod 1000 < 200 is evaluation",
                  vocab=list(policy.lib.vocab), embed=embed, hidden=hidden, width=width)
    return policy, report


def save(policy, report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=policy.state_dict(), report=report), path)


def load_into(policy, path) -> dict:
    """Copy matching weights; token-indexed rows are matched by token name.

    Returns a report of copied, row-mapped and skipped tensors.
    """
    checkpoint = torch.load(path, map_location="cpu")
    state, vocab = checkpoint["state"], checkpoint["report"]["vocab"]
    own = policy.state_dict()
    mine = list(policy.lib.vocab)
    copied, mapped, skipped = [], [], []
    for name, tensor in state.items():
        if name not in own:
            skipped.append(name)
            continue
        target = own[name]
        if target.shape == tensor.shape and (len(mine) == len(vocab) and mine == vocab
                                             or not _token_indexed(name)):
            own[name] = tensor.clone()
            copied.append(name)
        elif _token_indexed(name) and target.shape[1:] == tensor.shape[1:]:
            rows = target.clone()
            index = {t: i for i, t in enumerate(vocab)}
            for i, token in enumerate(mine[:len(rows)]):
                if token in index and index[token] < len(tensor):
                    rows[i] = tensor[index[token]]
            own[name] = rows
            mapped.append(name)
        else:
            skipped.append(name)
    policy.load_state_dict(own)
    return dict(copied=copied, mapped=mapped, skipped=skipped)


def _token_indexed(name: str) -> bool:
    return name.startswith(("decoder.embed", "decoder.proj", "bias_decoder"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--features", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    steps = args.steps or (60 if args.smoke else 2000)
    reports = {}
    for context in (True, False):
        policy, report = pretrain(steps=steps, seed=args.seed, context=context,
                                  n_features=args.features, eval_tasks=20 if args.smoke else 200)
        reports["context" if context else "context_free"] = report
        if context:
            save(policy, report, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps({k: dict(eval_nll=v["eval_nll"], train=v["final_train_nll"])
                      for k, v in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
