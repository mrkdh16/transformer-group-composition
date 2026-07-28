"""exp04: does the k=2 mechanism hold across seeds and group sizes, and does it
change at k=3?

exp02 on C59 found, for a single seed:
  k=2 -- attention is uniform pooling (uniform-attn ablation keeps 100%)
  k=3 -- attention is input-dependent and load-bearing (ablation drops to 55%)
plus neurons clustering onto a handful of frequencies in both cases.

This runs multiple seeds and a range of cyclic group orders to check (a) that the
k=2/k=3 attention difference is real and not seed noise, and (b) how the number of
frequency clusters scales with |G| -- Wei et al. report O(log n) neural
representations for dihedral/cyclic groups.

Usage:
    python experiments/exp04_scaling.py --groups C13 C23 C31 C43 C59 --ks 2 3 --seeds 0 1 2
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


def conj_classes(freqs, group) -> set:
    """Fold a set of irrep indices into conjugate-pair classes."""
    inv = Fo._inverse_element(group)
    return {tuple(sorted((int(f), int(inv[f])))) for f in freqs}


def analyze(model, data, G, k, device, min_cluster_frac=0.02):
    W_E = model.W_E.detach().float().cpu().numpy()
    emb_spec = Fo.embedding_spectrum(W_E, G)
    emb_freqs = Fo.key_frequencies(emb_spec, threshold_frac=0.01)

    sig = Fo.all_signals(model, G, k, device)
    rep = Fo.frequency_report(sig["pre"], G, k)
    live = rep.norms > 1e-3 * rep.norms.max()

    sizes = rep.cluster_sizes()
    n_live = int(live.sum())
    big = [f for f, c in sizes.items() if c >= min_cluster_frac * n_live]

    align_post = Fo.composition_alignment(sig["post"], G, k)
    return {
        "n_emb_freq_classes": len(conj_classes(emb_freqs, G)),
        "emb_key_power": float(emb_spec[emb_freqs].sum()),
        "n_freq_clusters": len(conj_classes(big, G)),
        "cluster_sizes": {str(f): int(c) for f, c in sizes.items()},
        "n_live_neurons": n_live,
        "preact_concentration_mean": float(rep.concentration[live].mean()),
        "slot_frequency_consistency": float(rep.consistent[live].mean()),
        "post_alignment_mean": float(align_post[live].mean()),
        "logit_composition_power": Fo.logit_composition_power(sig["logits"], G, k),
        "logit_composition_chance": (G.order - 1) / G.order ** (k + 1),
        "attention": attention_stats(model, G, k, device),
        "acc_uniform_attn": uniform_attention_accuracy(model, data, device),
        "acc_attn_deleted": value_only_accuracy(model, data, device),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", default=["C13", "C23", "C31", "C43", "C59"])
    p.add_argument("--ks", nargs="+", type=int, default=[2, 3])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-mlp", type=int, default=512)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--no-early-stop", action="store_true",
                   help="run the full step budget. Early stopping makes steps_run vary "
                        "with n, which confounds weight-decay pruning of frequencies "
                        "with the n-scaling we are trying to measure.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tag", default="exp04")
    args = p.parse_args()

    outdir = ROOT / "results"; outdir.mkdir(exist_ok=True)
    outpath = outdir / f"{args.tag}.json"
    runs = []

    for spec in args.groups:
        G = groups.from_spec(spec)
        for k in args.ks:
            for seed in args.seeds:
                data = D.build(G, k=k, train_frac=args.train_frac, seed=seed)
                mcfg = Config(n=G.order, k=k, d_model=args.d_model,
                              n_heads=args.n_heads, d_mlp=args.d_mlp)
                tcfg = TrainConfig(steps=args.steps, lr=args.lr,
                                   weight_decay=args.weight_decay,
                                   batch_size=args.batch_size, lr_schedule="cosine",
                                   warmup_steps=200, seed=seed,
                                   stop_at_test_acc=None if args.no_early_stop else 0.999)
                print(f"\n=== {spec} k={k} seed={seed} ===", flush=True)
                model, hist, final = train(data, mcfg, tcfg, device=args.device, verbose=False)
                info = analyze(model, data, G, k, args.device)
                print(f"  acc {final['final_test_acc']:.2%} | freq clusters {info['n_freq_clusters']} "
                      f"| logit-comp {info['logit_composition_power']:.3f} "
                      f"| unif-attn {info['acc_uniform_attn']:.2%} "
                      f"| slot-consist {info['slot_frequency_consistency']:.2%}", flush=True)
                runs.append({"group": spec, "n": G.order, "k": k, "seed": seed,
                             **final, **info})
                outpath.write_text(json.dumps(runs, indent=2))

    print(f"\nwrote {outpath}")


if __name__ == "__main__":
    main()
