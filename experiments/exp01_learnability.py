"""exp01: can a 1-layer transformer learn abelian group composition at k=2 and k=3?

Bar is held-out accuracy on a partition of the full n^k input space, so high test
accuracy cannot come from memorization.

Usage:
    python experiments/exp01_learnability.py --groups C59 --ks 2 3 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

from tgc import data as D
from tgc import groups
from tgc.model import Config
from tgc.train import TrainConfig, train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", default=["C59"])
    p.add_argument("--ks", nargs="+", type=int, default=[2, 3])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-mlp", type=int, default=512)
    p.add_argument("--act", default="relu")
    p.add_argument("--steps", type=int, default=25_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--loss", default="ce")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tag", default="exp01")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    outdir = ROOT / "results"
    outdir.mkdir(exist_ok=True)
    outpath = Path(args.out) if args.out else outdir / f"{args.tag}.json"

    runs = []
    for spec in args.groups:
        G = groups.from_spec(spec)
        for k in args.ks:
            for seed in args.seeds:
                data = D.build(G, k=k, train_frac=args.train_frac, seed=seed)
                mcfg = Config(
                    n=G.order, k=k, d_model=args.d_model,
                    n_heads=args.n_heads, d_mlp=args.d_mlp, act=args.act,
                )
                tcfg = TrainConfig(
                    steps=args.steps, lr=args.lr, weight_decay=args.weight_decay,
                    batch_size=args.batch_size, loss=args.loss, seed=seed,
                    stop_at_test_acc=0.999,
                )
                print(f"\n=== {data.summary()} | seed {seed} | "
                      f"d_model={args.d_model} d_mlp={args.d_mlp} ===", flush=True)
                model, hist, final = train(data, mcfg, tcfg, device=args.device)
                print(f"  -> test acc {final['final_test_acc']:.2%} "
                      f"(best {final['best_test_acc']:.2%})", flush=True)

                runs.append({
                    "group": spec, "n": G.order, "k": k, "seed": seed,
                    "model_cfg": mcfg.to_dict(), "train_cfg": tcfg.to_dict(),
                    "train_frac": args.train_frac,
                    "n_train": len(data.train_y), "n_test": len(data.test_y),
                    **final, "history": hist.to_dict(),
                })
                outpath.write_text(json.dumps(runs, indent=2))

    print(f"\nwrote {outpath}")
    print("\n=== summary ===")
    print(f"{'group':10s} {'k':>2s} {'seed':>4s} {'test acc':>9s} {'best':>8s} {'steps':>7s} {'time':>7s}")
    for r in runs:
        print(f"{r['group']:10s} {r['k']:2d} {r['seed']:4d} {r['final_test_acc']:9.2%} "
              f"{r['best_test_acc']:8.2%} {r['steps_run']:7d} {r['wall_time_s']:6.1f}s")


if __name__ == "__main__":
    main()
