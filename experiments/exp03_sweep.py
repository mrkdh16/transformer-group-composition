"""exp03: is the k=3 plateau a capacity limit or an optimization limit?

exp01 found k=2 solved in 800 steps but k=3 stuck at ~94-98% with train == test,
so the shortfall is not overfitting. This sweeps MLP width, weight decay and the
LR schedule to separate the two explanations.

Marchetti-Kunin's cyclic width bound H >= (k+1)2^(k-1) floor(|G|/2) gives 174 for
k=2 and 464 for k=3 at |G|=59 -- reported alongside each run for reference. It is
derived for a 2-layer polynomial-activation MLP, not this architecture, so it is
an orientation point rather than a prediction we expect to hold exactly.

Usage:
    python experiments/exp03_sweep.py --k 3 --d-mlps 256 512 1024 2048 --device cuda:0
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tgc import data as D
from tgc import groups
from tgc.model import Config
from tgc.train import TrainConfig, train


def mk_width_bound(n: int, k: int) -> int:
    return (k + 1) * 2 ** (k - 1) * (n // 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="C59")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--d-mlps", nargs="+", type=int, default=[256, 512, 1024, 2048])
    p.add_argument("--weight-decays", nargs="+", type=float, default=[1.0])
    p.add_argument("--lr-schedules", nargs="+", default=["cosine"])
    p.add_argument("--lrs", nargs="+", type=float, default=[1e-3])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--steps", type=int, default=30_000)
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tag", default="exp03")
    args = p.parse_args()

    G = groups.from_spec(args.group)
    bound = mk_width_bound(G.order, args.k)
    outdir = ROOT / "results"; outdir.mkdir(exist_ok=True)
    outpath = outdir / f"{args.tag}.json"

    print(f"group {args.group} (n={G.order}), k={args.k}, "
          f"Marchetti-Kunin cyclic width bound = {bound}", flush=True)

    runs = []
    grid = list(itertools.product(args.d_mlps, args.weight_decays, args.lr_schedules,
                                 args.lrs, args.seeds))
    for d_mlp, wd, sched, lr, seed in grid:
        data = D.build(G, k=args.k, train_frac=args.train_frac, seed=seed)
        mcfg = Config(n=G.order, k=args.k, d_model=args.d_model,
                      n_heads=args.n_heads, d_mlp=d_mlp)
        tcfg = TrainConfig(steps=args.steps, lr=lr, weight_decay=wd,
                           batch_size=args.batch_size, lr_schedule=sched,
                           warmup_steps=200, seed=seed, stop_at_test_acc=0.999)
        print(f"\n=== d_mlp={d_mlp} wd={wd} sched={sched} lr={lr} seed={seed} ===", flush=True)
        _, hist, final = train(data, mcfg, tcfg, device=args.device)
        print(f"  -> test {final['final_test_acc']:.2%} (best {final['best_test_acc']:.2%})", flush=True)
        runs.append({
            "group": args.group, "n": G.order, "k": args.k, "seed": seed,
            "d_mlp": d_mlp, "weight_decay": wd, "lr_schedule": sched, "lr": lr,
            "width_bound_mk": bound,
            "model_cfg": mcfg.to_dict(), "train_cfg": tcfg.to_dict(),
            **final, "history": hist.to_dict(),
        })
        outpath.write_text(json.dumps(runs, indent=2))

    print(f"\nwrote {outpath}\n\n=== summary (MK bound {bound}) ===")
    print(f"{'d_mlp':>6s} {'wd':>5s} {'sched':>9s} {'lr':>7s} {'seed':>4s} "
          f"{'final':>8s} {'best':>8s} {'steps':>7s}")
    for r in runs:
        print(f"{r['d_mlp']:6d} {r['weight_decay']:5.2f} {r['lr_schedule']:>9s} "
              f"{r['lr']:7.1e} {r['seed']:4d} {r['final_test_acc']:8.2%} "
              f"{r['best_test_acc']:8.2%} {r['steps_run']:7d}")


if __name__ == "__main__":
    main()
