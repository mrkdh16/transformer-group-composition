"""exp06: other group structures, k=3, in the exp05 minimal regime.

Same stripped-down setup as exp05 -- no embedding/unembedding (the one-hot rows
of X *are* the residual stream), one attention head, vanishing init
(`init_scale=0.05`), plain full-batch gradient descent (no momentum, no weight
decay) at a learning rate calibrated to sit in the gradient-flow regime -- but
now on three groups that break the abelian assumption in different ways:

    C5xC5   order 25, abelian but not cyclic (rank 2)
    D5      order 10, non-abelian, solvable
    A5      order 60, non-abelian, *not* solvable (the smallest such group)

Non-abelian means g_1 g_2 g_3 is no longer order-invariant, so the model needs
positional information. Three schemes are compared (`tgc.model.Config`):

    none      the exp05 architecture, kept as a control. It cannot see the order
              of the first two slots at all, so its accuracy is capped at
              (1 + k(G)/|G|)/2 -- exactly right on commuting pairs, coin-flip
              elsewhere. That ceiling is 100% / 70% / 54.17% for C5xC5 / D5 / A5.
    onehot    the minimal scheme: k extra residual dimensions carrying the
              identity matrix. Zero learned parameters.
    learned   a learned (k, d_model) matrix added to the residual stream.

Usage:
    python experiments/exp06_nonabelian.py --lr-check --group A5 --lr 1.0
    python experiments/exp06_nonabelian.py --group D5 --pos onehot none learned \
        --seeds 0 1 2 --steps 100000 --device cuda:0 --tag exp06_D5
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
from tgc import isotypic as I
from tgc.finite_groups import FiniteGroup, from_spec
from tgc.model import Config
from tgc.train import TrainConfig, evaluate, train

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp02_mechanism import attention_stats
from exp05_minimal import gradient_flow_diagnostic


def _eval_split(data):
    """Held-out split if there is one, else the training set (population runs)."""
    if len(data.test_y):
        return data.test_idx, data.test_y, "test"
    return data.train_idx, data.train_y, "train"


@torch.no_grad()
def uniform_attention_accuracy(model, data, device):
    """Accuracy with the attention pattern forced uniform over the k columns."""
    orig = model.attn.forward

    def uniform_forward(x, cache=None):
        v = torch.einsum("bkd,hde->bhke", x, model.attn.W_V)
        z = v.mean(dim=2, keepdim=True).expand(-1, -1, x.shape[1], -1)
        return torch.einsum("bhqe,hed->bqd", z, model.attn.W_O)

    model.attn.forward = uniform_forward
    idx, y, _ = _eval_split(data)
    _, acc = evaluate(model, idx.to(device), y.to(device), data.n, "ce")
    model.attn.forward = orig
    return acc


@torch.no_grad()
def value_only_accuracy(model, data, device):
    """Accuracy with the whole attention block deleted (residual stream only)."""
    orig = model.attn.forward
    model.attn.forward = lambda x, cache=None: torch.zeros_like(x)
    idx, y, _ = _eval_split(data)
    _, acc = evaluate(model, idx.to(device), y.to(device), data.n, "ce")
    model.attn.forward = orig
    return acc


def transition_step(hist, key="test_acc", thresh=0.5):
    """First recorded step at which `key` crosses `thresh`; None if it never does."""
    for s, v in zip(hist["step"], hist[key]):
        if v == v and v >= thresh:
            return int(s)
    return None


def analyze(model, data, G: FiniteGroup, k: int, device, min_cluster_frac=0.02):
    """Isotypic (non-abelian Fourier) analysis + the exp05 attention ablations."""
    sig = Fo.all_signals(model, G, k, device)
    rep = I.irrep_report(sig["pre"], G, k)
    live = rep.norms > 1e-3 * rep.norms.max()
    n_live = int(live.sum())

    sizes = rep.cluster_sizes(live)
    big = [r for r, c in sizes.items() if c >= min_cluster_frac * max(n_live, 1)]
    labels = G.irrep_labels()

    add = I.additive_fraction(sig["pre"], k)
    prod = I.product_alignment(sig["post"], G, k)
    return {
        "n_irreps": int(len(labels)),
        "n_irrep_clusters": len(big),
        "irrep_clusters": {labels[r]: int(c) for r, c in sizes.items()},
        "n_live_neurons": n_live,
        "preact_concentration_mean": float(rep.concentration[live].mean()) if n_live else 0.0,
        "slot_irrep_consistency": float(rep.consistent[live].mean()) if n_live else 0.0,
        "preact_additive_fraction": float(add[live].mean()) if n_live else float("nan"),
        "post_product_alignment": float(prod[live].mean()) if n_live else float("nan"),
        "logit_answer_power": I.logit_answer_power(sig["logits"], G, k),
        "logit_answer_chance": I.logit_answer_chance(G, k),
        "attention": attention_stats(model, G, k, device),
        "acc_uniform_attn": uniform_attention_accuracy(model, data, device),
        "acc_attn_deleted": value_only_accuracy(model, data, device),
        "acc_pos_deleted": I.position_deleted_accuracy(model, data, device),
        "order": I.order_sensitivity(model, G, k, device),
    }


def run_one(spec, k, pos, seed, args, outpath, runs, d_mlp=None):
    G = from_spec(spec)
    data = D.build(G, k=k, train_frac=args.train_frac, seed=seed, max_tuples=args.max_tuples)
    mcfg = Config(n=G.order, k=k, n_heads=args.n_heads, d_mlp=d_mlp, act=args.act,
                  init_scale=args.init_scale, no_embed=True, pos_encoding=pos,
                  pos_scale=args.pos_scale)
    tcfg = TrainConfig(steps=args.steps, lr=args.lr, weight_decay=args.weight_decay,
                       batch_size=args.batch_size, lr_schedule="constant", warmup_steps=0,
                       eval_every=args.eval_every, seed=seed, optimizer=args.optimizer,
                       stop_at_test_acc=None)
    n_seen = len(data.train_y) + len(data.test_y)
    print(f"\n=== {data.summary()} | pos={pos} d_model={mcfg.d_model} d_mlp={mcfg.d_mlp} "
          f"seed={seed} | {'non-abelian' if not G.abelian else 'abelian'}, "
          f"{G.n_classes} classes, order-blind ceiling "
          f"{(1 + G.commuting_fraction) / 2:.2%} ===", flush=True)

    model, hist, final = train(data, mcfg, tcfg, device=args.device, verbose=True)
    info = analyze(model, data, G, k, args.device)
    print(f"  acc {final['final_test_acc']:.2%} (train {final['final_train_acc']:.2%}) "
          f"| irrep clusters {info['n_irrep_clusters']}/{info['n_irreps']} "
          f"| answer-power {info['logit_answer_power']:.3f} "
          f"| additive {info['preact_additive_fraction']:.3f} "
          f"| unif-attn {info['acc_uniform_attn']:.2%} "
          f"| pos-deleted {info['acc_pos_deleted']:.2%} "
          f"| order-change {info['order']['model_change_rate']:.3f}", flush=True)

    runs.append({
        "group": spec, "n": G.order, "k": k, "pos_encoding": pos, "seed": seed,
        "abelian": G.abelian, "solvable": spec != "A5",
        "n_classes": G.n_classes, "commuting_fraction": G.commuting_fraction,
        "order_blind_ceiling": (1 + G.commuting_fraction) / 2,
        "irrep_dims": G.irrep_dims.tolist(),
        "n_heads": args.n_heads, "d_model": mcfg.d_model, "d_mlp": mcfg.d_mlp,
        "n_train": len(data.train_y), "n_test": len(data.test_y),
        "n_tuples_seen": n_seen, "coverage": n_seen / G.order ** k,
        "width_bound_mk": (k + 1) * 2 ** (k - 1) * (G.order // 2),
        "chance_acc": 1.0 / G.order,
        "transition_step": transition_step(hist.to_dict()),
        "model_cfg": mcfg.to_dict(), "train_cfg": tcfg.to_dict(),
        "history": hist.to_dict(), **final, **info,
    })
    outpath.write_text(json.dumps(runs, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="D5")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--pos", nargs="+", default=["onehot"],
                   choices=["none", "onehot", "learned"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--d-mlp", nargs="+", type=int, default=[None],
                   help="MLP widths to sweep; default None = 4 * d_model")
    p.add_argument("--n-heads", type=int, default=1)
    p.add_argument("--act", default="relu")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--init-scale", type=float, default=0.05)
    p.add_argument("--pos-scale", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--optimizer", default="sgd")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--max-tuples", type=int, default=2_000_000)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tag", default="exp06")
    p.add_argument("--lr-check", action="store_true",
                   help="run the half-lr/double-steps gradient-flow diagnostic and exit")
    args = p.parse_args()

    outdir = ROOT / "results"; outdir.mkdir(exist_ok=True)

    if args.lr_check:
        G = from_spec(args.group)
        data = D.build(G, k=args.k, train_frac=args.train_frac, seed=args.seeds[0],
                       max_tuples=args.max_tuples)
        mcfg = Config(n=G.order, k=args.k, n_heads=args.n_heads, d_mlp=args.d_mlp[0],
                      act=args.act, init_scale=args.init_scale, no_embed=True,
                      pos_encoding=args.pos[0], pos_scale=args.pos_scale)
        tcfg = TrainConfig(steps=args.steps, lr=args.lr, weight_decay=args.weight_decay,
                           batch_size=args.batch_size, lr_schedule="constant", warmup_steps=0,
                           eval_every=max(1, args.eval_every // 4), seed=args.seeds[0],
                           optimizer=args.optimizer, stop_at_test_acc=None)
        print(f"=== lr-check {args.group} k={args.k} pos={args.pos[0]} lr={args.lr} ===", flush=True)
        result = gradient_flow_diagnostic(data, mcfg, tcfg, args.device)
        result |= {"group": args.group, "k": args.k, "pos_encoding": args.pos[0]}
        outpath = outdir / f"{args.tag}_lrcheck.json"
        outpath.write_text(json.dumps(result, indent=2))
        print(f"\nwrote {outpath}")
        return

    outpath = outdir / f"{args.tag}.json"
    runs: list[dict] = []
    for pos in args.pos:
        for d_mlp in args.d_mlp:
            for seed in args.seeds:
                run_one(args.group, args.k, pos, seed, args, outpath, runs, d_mlp=d_mlp)

    print(f"\nwrote {outpath}")


if __name__ == "__main__":
    main()
