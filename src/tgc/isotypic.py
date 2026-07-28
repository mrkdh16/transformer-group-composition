"""Fourier analysis of a trained model on an arbitrary finite group.

`fourier.py` assumes every irrep is one-dimensional, so "power at frequency r" is
just |DFT|^2. That breaks for D5 and A5. The general replacement is the isotypic
decomposition of L^2(G): the space of functions on G splits, canonically and
orthogonally, into one block per irrep,

    L^2(G) = (+)_rho V_rho ,     dim V_rho = d_rho^2 ,

and the projector onto each block is built from the character alone
(`FiniteGroup.isotypic_projectors`). Power per block is then the exact analogue
of power per frequency, and for an abelian group it *is* power per frequency.

Two things the abelian pipeline could take for granted and this one cannot:

  * **Preactivations are no longer additive across input slots.** In the abelian
    runs attention converged to a fixed uniform pattern, which makes the MLP
    preactivation a sum u_1(g_1) + ... + u_k(g_k) and lets the whole analysis run
    on the k one-dimensional marginals. Once attention becomes input-dependent
    that fails, so `additive_fraction` measures how badly before the marginal
    analysis is read.
  * **"Composition-aligned" power cannot be indexed by a tuple of irreps.** The
    replacement is basis-free: project onto the subspace of signals that depend
    on the inputs only through the product g_1...g_k (`product_alignment`), and
    on logits that depend on (inputs, class) only through p^{-1}c
    (`logit_answer_power`). Both reduce to the abelian versions in `fourier.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .finite_groups import FiniteGroup


def _tuples(n: int, k: int) -> np.ndarray:
    """All n^k input tuples in the enumeration order used by `fourier.all_signals`."""
    flat = np.arange(n**k)
    return np.stack([(flat // n ** (k - 1 - j)) % n for j in range(k)], axis=1)


def slot_marginals(signal: np.ndarray, k: int) -> np.ndarray:
    """(k, n, channels) centered marginal of each input slot."""
    axes = tuple(range(k))
    out = []
    for j in range(k):
        other = tuple(a for a in axes if a != j)
        m = signal.mean(axis=other)
        out.append(m - m.mean(axis=0, keepdims=True))
    return np.stack(out, axis=0)


def additive_fraction(signal: np.ndarray, k: int) -> np.ndarray:
    """Per-channel fraction of variance explained by the additive part sum_j u_j(g_j).

    1.0 means the channel is exactly a sum of per-slot terms, which is what a
    linear readout of a *fixed* attention pattern gives. Anything below 1
    is signal that only an input-dependent attention pattern could have put there.
    """
    axes = tuple(range(k))
    n = signal.shape[0]
    centered = signal - signal.mean(axis=axes, keepdims=True)
    total = (centered ** 2).sum(axis=axes)
    u = slot_marginals(signal, k)
    # cross terms vanish: distinct slots are independent axes and each u_j is centered
    add = n ** (k - 1) * (u ** 2).sum(axis=(0, 1))
    return add / np.where(total == 0, 1.0, total)


def isotypic_power(signal_on_G: np.ndarray, G: FiniteGroup) -> np.ndarray:
    """(n_irreps, channels) power of each column of ``signal_on_G`` per isotypic block.

    ``signal_on_G`` is (|G|, channels).
    """
    P = G.isotypic_projectors()                        # (n_irreps, n, n)
    proj = np.einsum("rxy,yc->rxc", P, signal_on_G.astype(np.complex128))
    return (np.abs(proj) ** 2).sum(axis=1).real


@dataclass
class IrrepReport:
    """Per-neuron dominant irrep of the preactivation, in the isotypic basis."""

    dominant: np.ndarray        # (d_mlp,) index of the irrep carrying most power
    concentration: np.ndarray   # (d_mlp,) fraction of non-trivial power on it
    slot_dominant: np.ndarray   # (k, d_mlp)
    consistent: np.ndarray      # (d_mlp,) bool: every slot agrees on the irrep
    norms: np.ndarray           # (d_mlp,) L2 norm of the centered preactivation
    power: np.ndarray           # (n_irreps, d_mlp) power summed over slots

    def cluster_sizes(self, live: np.ndarray | None = None) -> dict[int, int]:
        d = self.dominant if live is None else self.dominant[live]
        vals, counts = np.unique(d, return_counts=True)
        order = np.argsort(-counts)
        return {int(vals[i]): int(counts[i]) for i in order}


def irrep_report(preacts: np.ndarray, G: FiniteGroup, k: int) -> IrrepReport:
    """Cluster neurons by the isotypic block their preactivation marginals live on.

    The trivial irrep is dropped: it is the mean activation, which says nothing
    about which elements were composed.
    """
    u = slot_marginals(preacts, k)                     # (k, n, d_mlp)
    per_slot = np.stack([isotypic_power(u[j], G) for j in range(k)], axis=0)  # (k, n_irreps, d)
    per_slot[:, 0] = 0.0                               # trivial irrep = DC
    total = per_slot.sum(axis=0)                       # (n_irreps, d_mlp)

    dominant = total.argmax(axis=0)
    denom = total.sum(axis=0)
    d_mlp = preacts.shape[-1]
    conc = total[dominant, np.arange(d_mlp)] / np.where(denom == 0, 1.0, denom)

    slot_dominant = per_slot.argmax(axis=1)            # (k, d_mlp)
    consistent = np.all(slot_dominant == dominant[None, :], axis=0)

    axes = tuple(range(k))
    centered = preacts - preacts.mean(axis=axes, keepdims=True)
    norms = np.sqrt((centered ** 2).sum(axis=axes)).ravel()
    return IrrepReport(dominant, conc, slot_dominant, consistent, norms, total)


def product_alignment(signal: np.ndarray, G: FiniteGroup, k: int) -> np.ndarray:
    """Per-channel fraction of power depending on the inputs only through the product.

    The abelian version (`fourier.composition_alignment`) measures power on irrep
    tuples (r,...,r); here it is the same subspace, described directly: signals of
    the form h(g_1...g_k). The projection is the orbit average over tuples with
    equal product. Only meaningful *after* a nonlinearity.
    """
    n = G.order
    flat = signal.reshape(n**k, -1)
    centered = flat - flat.mean(axis=0, keepdims=True)
    p = G.compose(_tuples(n, k))
    counts = np.bincount(p, minlength=n).astype(np.float64)
    sums = np.zeros((n, centered.shape[1]))
    np.add.at(sums, p, centered)
    h = sums / counts[:, None]
    num = (counts[:, None] * h ** 2).sum(axis=0)
    den = (centered ** 2).sum(axis=0)
    return num / np.where(den == 0, 1.0, den)


def logit_answer_power(logits: np.ndarray, G: FiniteGroup, k: int) -> float:
    """Fraction of logit power that is a function of ``p(g)^{-1} c`` alone.

    Those are exactly the logit shapes that implement "score class c by how close
    it is to the product": the answer structure. For an abelian group this is the
    same subspace as `fourier.logit_composition_power`'s (r,...,r; r^-1) bins.

    Logits are centered over the input tuples *and* over the class axis; a
    component constant across classes cannot move an argmax but would otherwise
    sit in the denominator.
    """
    n = G.order
    flat = logits.reshape(n**k, n).astype(np.float64)
    centered = flat - flat.mean(axis=0, keepdims=True)
    centered = centered - centered.mean(axis=1, keepdims=True)

    p = G.compose(_tuples(n, k))
    cols = G.cayley[p]                                 # cols[t, m] = p_t * m
    vals = np.take_along_axis(centered, cols, axis=1)  # vals[t, m] = L[t, p_t m]
    F = vals.mean(axis=0)
    num = (n**k) * (F ** 2).sum()
    den = (centered ** 2).sum()
    return float(num / den) if den > 0 else 0.0


def logit_answer_chance(G: FiniteGroup, k: int) -> float:
    """dim(answer subspace) / dim(doubly-centered logit space) = 1/(n^k - 1)."""
    return 1.0 / (G.order ** k - 1)


# --------------------------------------------------------------------------
# behavioural probes
# --------------------------------------------------------------------------

@torch.no_grad()
def order_sensitivity(model, G: FiniteGroup, k: int, device, n_sample=200_000, seed=0) -> dict:
    """How often swapping the first two inputs changes the prediction, vs the target.

    A model with no positional information is exactly invariant to that swap, so
    `model_change_rate` is 0 for it and `target_change_rate` (= 1 - k(G)/|G|) is
    the accuracy it has to give up.
    """
    n = G.order
    rng = np.random.default_rng(seed)
    total = n**k
    flat = rng.choice(total, size=min(n_sample, total), replace=False)
    tup = np.stack([(flat // n ** (k - 1 - j)) % n for j in range(k)], axis=1)
    swapped = tup.copy()
    swapped[:, [0, 1]] = swapped[:, [1, 0]]

    model.eval()
    preds = []
    for arr in (tup, swapped):
        out = []
        for s in range(0, len(arr), 65_536):
            idx = torch.as_tensor(arr[s : s + 65_536], dtype=torch.long, device=device)
            out.append(model.forward_from_idx(idx, n).argmax(-1).cpu().numpy())
        preds.append(np.concatenate(out))

    y, y_swapped = G.compose(tup), G.compose(swapped)
    return {
        "model_change_rate": float((preds[0] != preds[1]).mean()),
        "target_change_rate": float((y != y_swapped).mean()),
        "acc_on_noncommuting": float((preds[0] == y)[y != y_swapped].mean())
        if (y != y_swapped).any() else float("nan"),
        "acc_on_commuting": float((preds[0] == y)[y == y_swapped].mean())
        if (y == y_swapped).any() else float("nan"),
        "order_blind_ceiling": (1.0 + G.commuting_fraction) / 2.0,
    }


@torch.no_grad()
def position_deleted_accuracy(model, data, device) -> float:
    """Accuracy with the positional signal zeroed at inference time."""
    cfg = model.cfg
    if cfg.pos_encoding == "none":
        return float("nan")
    from .train import evaluate

    if cfg.pos_encoding == "onehot":
        saved = model.pos_marker.clone()
        model.pos_marker.zero_()
    else:
        saved = model.W_pos.detach().clone()
        model.W_pos.data.zero_()
    idx = data.test_idx if len(data.test_y) else data.train_idx
    y = data.test_y if len(data.test_y) else data.train_y
    _, acc = evaluate(model, idx.to(device), y.to(device), data.n, "ce")
    if cfg.pos_encoding == "onehot":
        model.pos_marker.copy_(saved)
    else:
        model.W_pos.data.copy_(saved)
    return acc
