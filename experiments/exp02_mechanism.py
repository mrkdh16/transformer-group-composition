"""exp02: how does the 1-layer transformer do it?

Trains a model, then runs the Fourier pipeline (Wei et al. 2026, specialized to
the abelian case where all irreps are 1-D and the GFT is the DFT):

  1. Embedding spectrum      -- which irreps does W_E use at all?
  2. Neuron clustering       -- dominant irrep tuple per MLP neuron.
  3. Composition alignment   -- is neuron power on tuples (r,...,r), i.e. does the
                                neuron depend on the inputs only through g_1...g_k?
  4. Attention pattern       -- is attention doing anything beyond uniform pooling?
  5. Uniform-attention ablation -- replace the learned pattern with a uniform one
     and re-measure accuracy. This directly tests the prediction that the model is
     really a 2-layer MLP on a pooled sum of the inputs.

Usage:
    python experiments/exp02_mechanism.py --group C59 --k 2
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
from tgc.model import Config, OneLayerTransformer
from tgc.train import TrainConfig, evaluate, train


@torch.no_grad()
def attention_stats(model, group, k, device, n_sample=4096, seed=0):
    """Mean attention pattern at the last position, plus its dispersion."""
    n = group.order
    rng = np.random.default_rng(seed)
    idx = torch.as_tensor(rng.integers(0, n, size=(n_sample, k)), dtype=torch.long, device=device)
    cache = {}
    model.forward_from_idx(idx, n, cache)
    pat = cache["attn_pattern"][:, :, -1, :].float().cpu().numpy()   # (batch, heads, k)
    uniform = np.full(k, 1.0 / k)
    return {
        "mean_pattern_per_head": pat.mean(axis=0).tolist(),
        "std_pattern_per_head": pat.std(axis=0).tolist(),
        "max_abs_dev_from_uniform": float(np.abs(pat.mean(axis=0) - uniform).max()),
        "mean_input_dependence": float(pat.std(axis=0).mean()),
    }


@torch.no_grad()
def uniform_attention_accuracy(model, data, device):
    """Accuracy with the attention pattern forced to uniform over the k columns."""
    orig = model.attn.forward
    cfg = model.cfg

    def uniform_forward(x, cache=None):
        v = torch.einsum("bkd,hde->bhke", x, model.attn.W_V)
        z = v.mean(dim=2, keepdim=True).expand(-1, -1, x.shape[1], -1)
        return torch.einsum("bhqe,hed->bqd", z, model.attn.W_O)

    model.attn.forward = uniform_forward
    _, acc = evaluate(model, data.test_idx.to(device), data.test_y.to(device), data.n, "ce")
    model.attn.forward = orig
    return acc


@torch.no_grad()
def value_only_accuracy(model, data, device):
    """Accuracy with the whole attention block deleted (residual stream only)."""
    orig = model.attn.forward
    model.attn.forward = lambda x, cache=None: torch.zeros_like(x)
    _, acc = evaluate(model, data.test_idx.to(device), data.test_y.to(device), data.n, "ce")
    model.attn.forward = orig
    return acc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="C59")
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-mlp", type=int, default=512)
    p.add_argument("--steps", type=int, default=25_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr-schedule", default="cosine")
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tag", default=None)
    args = p.parse_args()

    device = args.device
    G = groups.from_spec(args.group)
    tag = args.tag or f"exp02_{args.group}_k{args.k}_s{args.seed}"
    outdir = ROOT / "results"; outdir.mkdir(exist_ok=True)

    data = D.build(G, k=args.k, train_frac=args.train_frac, seed=args.seed)
    print(f"=== {data.summary()} | seed {args.seed} ===", flush=True)

    mcfg = Config(n=G.order, k=args.k, d_model=args.d_model,
                  n_heads=args.n_heads, d_mlp=args.d_mlp)
    tcfg = TrainConfig(steps=args.steps, lr=args.lr, weight_decay=args.weight_decay,
                       batch_size=args.batch_size, lr_schedule=args.lr_schedule,
                       warmup_steps=200, seed=args.seed, stop_at_test_acc=0.999)
    model, hist, final = train(data, mcfg, tcfg, device=device)
    print(f"  -> test acc {final['final_test_acc']:.2%}", flush=True)
    torch.save({"cfg": mcfg.to_dict(), "state": model.state_dict()}, outdir / f"{tag}.pt")

    print("\n--- analysis ---", flush=True)
    W_E = model.W_E.detach().float().cpu().numpy()
    emb_spec = Fo.embedding_spectrum(W_E, G)
    key_freqs = Fo.key_frequencies(emb_spec, threshold_frac=0.01)
    print(f"embedding: {len(key_freqs)} irreps carry >=1% of power: {key_freqs}", flush=True)
    print(f"  power on those: {emb_spec[key_freqs].sum():.4f}", flush=True)

    sig = Fo.all_signals(model, G, args.k, device)
    pre, post, logits = sig["pre"], sig["post"], sig["logits"]

    # Preactivations are additive across slots, so cluster them by the single
    # irrep they live on (Wei et al.); composition alignment is meaningless here.
    rep = Fo.frequency_report(pre, G, args.k)
    live = rep.norms > 1e-3 * rep.norms.max()
    sizes = {str(kk): v for kk, v in rep.cluster_sizes().items()}
    print(f"live neurons: {int(live.sum())}/{len(live)}", flush=True)
    print(f"preact concentration on one irrep (live): mean {rep.concentration[live].mean():.4f} "
          f"median {np.median(rep.concentration[live]):.4f}", flush=True)
    print(f"slots agree on the same irrep: {rep.consistent[live].mean():.2%} of live neurons",
          flush=True)
    top = sorted(rep.cluster_sizes().items(), key=lambda kv: -kv[1])[:12]
    print(f"top frequency clusters (irrep -> #neurons): {top}", flush=True)

    # Cross terms only exist after the nonlinearity, so measure alignment there.
    align_post = Fo.composition_alignment(post, G, args.k)
    logit_align = Fo.logit_composition_power(logits, G, args.k)
    chance = (G.order - 1) / G.order ** (args.k + 1)
    print(f"composition alignment of post-ReLU acts (live): mean {align_post[live].mean():.4f} "
          f"median {np.median(align_post[live]):.4f}", flush=True)
    print(f"logit power on chi_r(g_1..g_k c^-1) bins: {logit_align:.4f} "
          f"(chance {chance:.2e})", flush=True)

    attn = attention_stats(model, G, args.k, device)
    print(f"attention: max |mean pattern - uniform| = {attn['max_abs_dev_from_uniform']:.4f}, "
          f"input dependence (std) = {attn['mean_input_dependence']:.4f}", flush=True)

    acc_uniform = uniform_attention_accuracy(model, data, device)
    acc_noattn = value_only_accuracy(model, data, device)
    print(f"ablations: learned {final['final_test_acc']:.2%} | "
          f"uniform-attn {acc_uniform:.2%} | attn-deleted {acc_noattn:.2%}", flush=True)

    result = {
        "group": args.group, "n": G.order, "k": args.k, "seed": args.seed,
        "model_cfg": mcfg.to_dict(), "train_cfg": tcfg.to_dict(),
        **final,
        "embedding_spectrum": emb_spec.tolist(),
        "key_frequencies": key_freqs,
        "key_freq_power": float(emb_spec[key_freqs].sum()),
        "n_live_neurons": int(live.sum()),
        "preact_concentration_mean": float(rep.concentration[live].mean()),
        "preact_concentration_median": float(np.median(rep.concentration[live])),
        "slot_frequency_consistency": float(rep.consistent[live].mean()),
        "post_alignment_mean": float(align_post[live].mean()),
        "post_alignment_median": float(np.median(align_post[live])),
        "logit_composition_power": logit_align,
        "logit_composition_chance": chance,
        "n_key_frequencies": len(key_freqs),
        "cluster_sizes": sizes,
        "attention": attn,
        "acc_uniform_attn": acc_uniform,
        "acc_attn_deleted": acc_noattn,
        "history": hist.to_dict(),
    }
    (outdir / f"{tag}.json").write_text(json.dumps(result, indent=2))
    print(f"\nwrote results/{tag}.json and results/{tag}.pt")


if __name__ == "__main__":
    main()
