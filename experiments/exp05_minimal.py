"""exp05: how minimal can this get?

No embedding/unembedding (the one-hot rows of X *are* the residual stream, and
the final residual stream *is* the logit vector -- see `Config.no_embed`),
vanishing init, plain full-batch gradient descent (no momentum, no weight
decay), and a learning rate small enough to sit in the gradient-flow regime
rather than being guessed from theory. Not chasing 100% accuracy here -- this
is a mechanistic probe of the barest architecture that can be asked the
question at all.

k=2 uses a single attention head (any n works; kept C59 for continuity with
earlier experiments). k=3 sweeps the number of heads, which requires a group
order with more divisors than a prime, hence the switch to C60.

Usage:
    # calibrate the learning rate first
    python experiments/exp05_minimal.py --lr-check --group C59 --k 2 --lr 0.1

    # then the real runs
    python experiments/exp05_minimal.py --group C59 --k 2 --n-heads 1
    python experiments/exp05_minimal.py --group C60 --k 3 --n-heads 1 2 3 4 5 6 10 12 15 20 30 60
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from tgc import data as D
from tgc import fourier as Fo
from tgc import groups
from tgc.model import Config
from tgc.train import TrainConfig, train

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp02_mechanism import attention_stats, uniform_attention_accuracy, value_only_accuracy
from exp04_scaling import conj_classes


def analyze_no_embed(model, data, G, k, device, min_cluster_frac=0.02):
    """Same as exp04.analyze(), minus the embedding spectrum -- there is no W_E."""
    sig = Fo.all_signals(model, G, k, device)
    rep = Fo.frequency_report(sig["pre"], G, k)
    live = rep.norms > 1e-3 * rep.norms.max()

    sizes = rep.cluster_sizes()
    n_live = int(live.sum())
    big = [f for f, c in sizes.items() if c >= min_cluster_frac * max(n_live, 1)]

    align_post = Fo.composition_alignment(sig["post"], G, k)
    return {
        "n_freq_clusters": len(conj_classes(big, G)),
        "cluster_sizes": {str(f): int(c) for f, c in sizes.items()},
        "n_live_neurons": n_live,
        "preact_concentration_mean": float(rep.concentration[live].mean()) if n_live else 0.0,
        "slot_frequency_consistency": float(rep.consistent[live].mean()) if n_live else 0.0,
        "post_alignment_mean": float(align_post[live].mean()) if n_live else 0.0,
        "logit_composition_power": Fo.logit_composition_power(sig["logits"], G, k),
        "logit_composition_chance": (G.order - 1) / G.order ** (k + 1),
        "attention": attention_stats(model, G, k, device),
        "acc_uniform_attn": uniform_attention_accuracy(model, data, device),
        "acc_attn_deleted": value_only_accuracy(model, data, device),
    }


def gradient_flow_diagnostic(data, mcfg, base_tcfg, device, verbose=True):
    """Train (lr, T) against (lr/2, 2T) from the same init and compare loss vs.
    physical time t = step * lr. Overlap means the discretization is fine enough
    that halving the step size again wouldn't change the trajectory -- the
    operational definition of "gradient-flow regime" for plain GD."""
    fast = base_tcfg
    slow_dict = fast.to_dict()
    slow_dict["lr"] = fast.lr / 2
    slow_dict["steps"] = fast.steps * 2
    slow_dict["eval_every"] = max(1, fast.eval_every // 2)
    slow = TrainConfig(**slow_dict)

    if verbose:
        print(f"  [lr-check] fast: lr={fast.lr:g} steps={fast.steps}  "
              f"slow: lr={slow.lr:g} steps={slow.steps}", flush=True)
    _, hist_fast, _ = train(data, mcfg, fast, device=device, verbose=False)
    _, hist_slow, _ = train(data, mcfg, slow, device=device, verbose=False)

    t_fast = np.array(hist_fast.step) * fast.lr
    t_slow = np.array(hist_slow.step) * slow.lr
    l_fast = np.array(hist_fast.train_loss)
    l_slow = np.array(hist_slow.train_loss)

    t_max = min(t_fast.max(), t_slow.max())
    mask = t_fast <= t_max
    l_slow_interp = np.interp(t_fast[mask], t_slow, l_slow)
    diff = np.abs(l_fast[mask] - l_slow_interp)
    rel = diff / np.maximum(l_fast[mask], 1e-8)

    out = {
        "lr_fast": fast.lr, "lr_slow": slow.lr,
        "steps_fast": fast.steps, "steps_slow": slow.steps,
        "traj_fast": {"t": t_fast.tolist(), "loss": l_fast.tolist()},
        "traj_slow": {"t": t_slow.tolist(), "loss": l_slow.tolist()},
        "max_abs_loss_diff": float(diff.max()),
        "mean_abs_loss_diff": float(diff.mean()),
        "max_rel_loss_diff": float(rel.max()),
        "mean_rel_loss_diff": float(rel.mean()),
        "final_train_loss_fast": float(l_fast[-1]),
        "final_train_loss_slow": float(l_slow[-1]),
    }
    if verbose:
        print(f"  [lr-check] mean rel diff {out['mean_rel_loss_diff']:.4f}, "
              f"max rel diff {out['max_rel_loss_diff']:.4f}", flush=True)
    return out


def run_one(spec, k, n_heads, seed, args, outpath, runs, d_mlp=None):
    G = groups.from_spec(spec)
    data = D.build(G, k=k, train_frac=args.train_frac, seed=seed, max_tuples=args.max_tuples)
    mcfg = Config(n=G.order, k=k, n_heads=n_heads, d_mlp=d_mlp, act=args.act,
                  init_scale=args.init_scale, no_embed=True)
    tcfg = TrainConfig(steps=args.steps, lr=args.lr, weight_decay=args.weight_decay,
                       batch_size=args.batch_size, lr_schedule="constant", warmup_steps=0,
                       eval_every=args.eval_every, seed=seed, optimizer=args.optimizer,
                       stop_at_test_acc=None)
    n_seen = len(data.train_y) + len(data.test_y)
    print(f"\n=== {data.summary()} | heads={n_heads} d_mlp={mcfg.d_mlp} seed={seed} "
          f"| init_scale={args.init_scale} lr={args.lr} opt={args.optimizer} ===", flush=True)
    model, hist, final = train(data, mcfg, tcfg, device=args.device, verbose=True)
    info = analyze_no_embed(model, data, G, k, args.device)
    print(f"  acc {final['final_test_acc']:.2%} | freq clusters {info['n_freq_clusters']} "
          f"| logit-comp {info['logit_composition_power']:.3f} "
          f"| unif-attn {info['acc_uniform_attn']:.2%} "
          f"| attn-deleted {info['acc_attn_deleted']:.2%}", flush=True)
    runs.append({"group": spec, "n": G.order, "k": k, "n_heads": n_heads, "seed": seed,
                 "d_mlp": mcfg.d_mlp, "n_train": len(data.train_y), "n_test": len(data.test_y),
                 "n_tuples_seen": n_seen, "coverage": n_seen / G.order**k,
                 "width_bound_mk": (k + 1) * 2 ** (k - 1) * (G.order // 2),
                 "model_cfg": mcfg.to_dict(), "train_cfg": tcfg.to_dict(),
                 "history": hist.to_dict(), **final, **info})
    outpath.write_text(json.dumps(runs, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="C59")
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--n-heads", nargs="+", type=int, default=[1])
    p.add_argument("--d-mlp", nargs="+", type=int, default=[None],
                   help="MLP widths to sweep; default None = 4 * d_model")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--act", default="relu")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--init-scale", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--optimizer", default="sgd")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--max-tuples", type=int, default=2_000_000)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tag", default="exp05")
    p.add_argument("--lr-check", action="store_true",
                   help="run the half-lr/double-steps calibration diagnostic and exit")
    args = p.parse_args()

    outdir = ROOT / "results"; outdir.mkdir(exist_ok=True)

    if args.lr_check:
        G = groups.from_spec(args.group)
        data = D.build(G, k=args.k, train_frac=args.train_frac, seed=args.seeds[0], max_tuples=args.max_tuples)
        mcfg = Config(n=G.order, k=args.k, n_heads=args.n_heads[0], d_mlp=args.d_mlp[0],
                      act=args.act, init_scale=args.init_scale, no_embed=True)
        tcfg = TrainConfig(steps=args.steps, lr=args.lr, weight_decay=args.weight_decay,
                           batch_size=args.batch_size, lr_schedule="constant", warmup_steps=0,
                           eval_every=max(1, args.eval_every // 4), seed=args.seeds[0],
                           optimizer=args.optimizer, stop_at_test_acc=None)
        result = gradient_flow_diagnostic(data, mcfg, tcfg, args.device)
        outpath = outdir / f"{args.tag}_lrcheck.json"
        outpath.write_text(json.dumps(result, indent=2))
        print(f"\nwrote {outpath}")
        return

    outpath = outdir / f"{args.tag}.json"
    runs = []
    for n_heads in args.n_heads:
        for d_mlp in args.d_mlp:
            for seed in args.seeds:
                run_one(args.group, args.k, n_heads, seed, args, outpath, runs, d_mlp=d_mlp)

    print(f"\nwrote {outpath}")


if __name__ == "__main__":
    main()
