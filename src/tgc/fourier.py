"""Group Fourier analysis of a trained model.

For a finite abelian group every irrep is one-dimensional, so the irreps are just
the characters and the group Fourier transform of a signal f: G -> R is

    fhat[r] = sum_g conj(chi_r(g)) f[g]

which for G = C_n is the ordinary DFT. A neuron's preactivation as a function of
the k inputs is a signal on G^k, and its GFT is the transform applied along each
of the k axes; the resulting power over irrep tuples (r_1, ..., r_k) is what we
cluster neurons by, following the pipeline in Wei et al. 2026.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .groups import AbelianGroup


def gft(signal: np.ndarray, group: AbelianGroup, axes: tuple[int, ...]) -> np.ndarray:
    """Group Fourier transform of ``signal`` along ``axes`` (each of length |G|)."""
    chars = group.characters().conj()          # (n_irreps, n_elements)
    out = signal.astype(np.complex128)
    for ax in axes:
        out = np.moveaxis(np.tensordot(chars, np.moveaxis(out, ax, 0), axes=(1, 0)), 0, ax)
    return out


def power_spectrum(signal: np.ndarray, group: AbelianGroup, axes: tuple[int, ...]) -> np.ndarray:
    """|GFT|^2, normalized to sum to 1 over the transformed axes."""
    s = np.abs(gft(signal, group, axes)) ** 2
    total = s.sum(axis=axes, keepdims=True)
    return s / np.where(total == 0, 1.0, total)


@torch.no_grad()
def all_preactivations(model, group: AbelianGroup, k: int, device, chunk: int = 8192) -> np.ndarray:
    """MLP preactivations at the last position over the *entire* input space G^k.

    Returns an array of shape (n,)*k + (d_mlp,), indexed by (g_1, ..., g_k, neuron).
    """
    n = group.order
    total = n**k
    d_mlp = model.cfg.d_mlp
    out = np.empty((total, d_mlp), dtype=np.float32)
    model.eval()
    for start in range(0, total, chunk):
        flat = np.arange(start, min(start + chunk, total))
        tup = np.stack([(flat // n ** (k - 1 - j)) % n for j in range(k)], axis=1)
        idx = torch.as_tensor(tup, dtype=torch.long, device=device)
        cache: dict = {}
        model.forward_from_idx(idx, n, cache)
        out[start : start + len(flat)] = cache["mlp_pre"][:, -1, :].float().cpu().numpy()
    return out.reshape((n,) * k + (d_mlp,))


@dataclass
class NeuronClustering:
    """Per-neuron dominant irrep tuple and how concentrated the neuron is on it."""

    dominant: np.ndarray        # (d_mlp, k) irrep index per input slot
    concentration: np.ndarray   # (d_mlp,) fraction of power on the dominant tuple (+ conjugate)
    labels: np.ndarray          # (d_mlp,) flat cluster id
    norms: np.ndarray           # (d_mlp,) L2 norm of the centered preactivation

    def cluster_sizes(self) -> dict[tuple, int]:
        out: dict[tuple, int] = {}
        for row in self.dominant:
            out[tuple(int(v) for v in row)] = out.get(tuple(int(v) for v in row), 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def cluster_neurons(
    preacts: np.ndarray,
    group: AbelianGroup,
    k: int,
    dead_threshold: float = 1e-6,
) -> NeuronClustering:
    """Cluster neurons by the irrep tuple carrying most of their preactivation power.

    The DC (trivial-irrep) component is removed first: a neuron's mean activation
    carries no information about which group elements were composed, and leaving
    it in would put every neuron in the trivial cluster.
    """
    n = group.order
    axes = tuple(range(k))
    centered = preacts - preacts.mean(axis=axes, keepdims=True)
    norms = np.sqrt((centered**2).sum(axis=axes)).ravel()

    spec = power_spectrum(centered, group, axes)          # (n,)*k + (d_mlp,)
    d_mlp = spec.shape[-1]
    flat = spec.reshape(-1, d_mlp)                        # (n^k, d_mlp)

    best = flat.argmax(axis=0)                            # (d_mlp,)
    dominant = np.stack([(best // n ** (k - 1 - j)) % n for j in range(k)], axis=1)

    # A real signal has conjugate-symmetric spectrum, so the dominant irrep always
    # comes with its conjugate. Count both toward the concentration.
    inv = _inverse_element(group)
    conj_flat = np.zeros_like(best)
    for j in range(k):
        conj_flat += inv[dominant[:, j]] * n ** (k - 1 - j)
    conc = flat[best, np.arange(d_mlp)].copy()
    same = conj_flat == best
    conc = conc + np.where(same, 0.0, flat[conj_flat, np.arange(d_mlp)])

    dominant[norms < dead_threshold] = -1
    labels = np.array([hash(tuple(r)) for r in dominant])
    _, labels = np.unique(dominant, axis=0, return_inverse=True)
    return NeuronClustering(dominant=dominant, concentration=conc, labels=labels, norms=norms)


def _inverse_element(group: AbelianGroup) -> np.ndarray:
    """Index of g^{-1} for each g."""
    d = group.digits
    inv_d = (-d) % np.array(group.factors)
    return group._digits_to_index(inv_d)


def embedding_spectrum(W_E: np.ndarray, group: AbelianGroup) -> np.ndarray:
    """Power per irrep of the token embedding, summed over d_model. Shape (n_irreps,)."""
    centered = W_E - W_E.mean(axis=0, keepdims=True)
    s = np.abs(gft(centered, group, axes=(0,))) ** 2
    p = s.sum(axis=1)
    return p / p.sum()


def key_frequencies(spectrum: np.ndarray, threshold_frac: float = 0.01) -> list[int]:
    """Irrep indices carrying at least ``threshold_frac`` of the total power."""
    return [int(i) for i in np.where(spectrum >= threshold_frac * spectrum.sum())[0]]


def composition_alignment(
    signal: np.ndarray, group: AbelianGroup, k: int
) -> np.ndarray:
    """Per-channel fraction of power lying on 'composition-aligned' irrep tuples.

    A tuple (r_1, ..., r_k) is composition-aligned when all r_j are equal. Those
    are exactly the components that depend on the inputs only through their
    product g_1...g_k, since chi_r(g_1)...chi_r(g_k) = chi_r(g_1...g_k). Power
    anywhere else encodes something other than the answer.

    IMPORTANT -- only apply this *after* a nonlinearity. MLP preactivations are a
    linear function of the token embeddings, hence additive across the k slots:
    pre(g_1,...,g_k) = u_1(g_1) + ... + u_k(g_k) + c. Their Fourier support lies
    entirely on the axis bins (0,..,r,..,0), so composition alignment is exactly
    zero by construction and says nothing about the model. Use it on post-ReLU
    activations and on the logits; use ``slot_spectra`` / ``frequency_report`` for
    preactivations.
    """
    axes = tuple(range(k))
    centered = signal - signal.mean(axis=axes, keepdims=True)
    spec = power_spectrum(centered, group, axes)
    d = spec.shape[-1]
    flat = spec.reshape(-1, d)
    n = group.order
    diag = np.array([sum(r * n ** (k - 1 - j) for j in range(k)) for r in range(n)])
    return flat[diag].sum(axis=0)


def slot_spectra(preacts: np.ndarray, group: AbelianGroup, k: int) -> np.ndarray:
    """Power per irrep, per input slot, per neuron. Shape (k, n_irreps, d_mlp).

    Because preactivations are additive across slots, the whole signal is
    characterized by its k one-dimensional marginals u_j(g_j). This computes the
    spectrum of each marginal, which is the right object for the Wei et al.
    neuron-clustering analysis.
    """
    axes = tuple(range(k))
    out = []
    for j in range(k):
        other = tuple(a for a in axes if a != j)
        marginal = preacts.mean(axis=other)                 # (n, d_mlp)
        marginal = marginal - marginal.mean(axis=0, keepdims=True)
        out.append(np.abs(gft(marginal, group, axes=(0,))) ** 2)
    return np.stack(out, axis=0)


@dataclass
class FrequencyReport:
    """Per-neuron dominant irrep and how cleanly it uses just that one."""

    dominant: np.ndarray        # (d_mlp,) irrep index carrying most power (summed over slots)
    concentration: np.ndarray   # (d_mlp,) fraction of power on {r*, r*^-1} across all slots
    slot_dominant: np.ndarray   # (k, d_mlp) per-slot argmax irrep
    consistent: np.ndarray      # (d_mlp,) bool: all slots agree on the same irrep (up to inverse)
    norms: np.ndarray           # (d_mlp,) L2 norm of the centered preactivation

    def cluster_sizes(self) -> dict[int, int]:
        vals, counts = np.unique(self.dominant, return_counts=True)
        order = np.argsort(-counts)
        return {int(vals[i]): int(counts[i]) for i in order}


def frequency_report(preacts: np.ndarray, group: AbelianGroup, k: int) -> FrequencyReport:
    """Cluster neurons by the single irrep their preactivation lives on."""
    n = group.order
    inv = _inverse_element(group)
    spec = slot_spectra(preacts, group, k)             # (k, n, d_mlp)
    total_per_freq = spec.sum(axis=0)                  # (n, d_mlp)

    # Fold each irrep with its conjugate, without double-counting self-conjugate
    # irreps (those with r = r^-1, e.g. frequency n/2 in an even cyclic group).
    self_conj = (inv == np.arange(n))[:, None]
    paired = np.where(self_conj, total_per_freq, total_per_freq + total_per_freq[inv])
    paired[0] = 0.0                                    # ignore the trivial irrep (DC)
    dominant = paired.argmax(axis=0)

    denom = total_per_freq.sum(axis=0)
    d = preacts.shape[-1]
    conc = paired[dominant, np.arange(d)] / np.where(denom == 0, 1.0, denom)

    slot_paired = np.where(self_conj[None], spec, spec + spec[:, inv])
    slot_paired[:, 0] = 0.0
    slot_dominant = slot_paired.argmax(axis=1)         # (k, d_mlp)
    consistent = np.all(
        (slot_dominant == dominant[None, :]) | (slot_dominant == inv[dominant][None, :]), axis=0
    )

    axes = tuple(range(k))
    centered = preacts - preacts.mean(axis=axes, keepdims=True)
    norms = np.sqrt((centered**2).sum(axis=axes)).ravel()
    return FrequencyReport(dominant, conc, slot_dominant, consistent, norms)


@torch.no_grad()
def all_signals(model, group: AbelianGroup, k: int, device, chunk: int = 8192) -> dict:
    """Preactivations, post-activations and logits over the entire input space G^k.

    Each is returned with shape (n,)*k + (channels,).
    """
    n = group.order
    total = n**k
    d_mlp, d_n = model.cfg.d_mlp, n
    pre = np.empty((total, d_mlp), dtype=np.float32)
    post = np.empty((total, d_mlp), dtype=np.float32)
    logits = np.empty((total, d_n), dtype=np.float32)
    model.eval()
    for start in range(0, total, chunk):
        flat = np.arange(start, min(start + chunk, total))
        tup = np.stack([(flat // n ** (k - 1 - j)) % n for j in range(k)], axis=1)
        idx = torch.as_tensor(tup, dtype=torch.long, device=device)
        cache: dict = {}
        out = model.forward_from_idx(idx, n, cache)
        sl = slice(start, start + len(flat))
        pre[sl] = cache["mlp_pre"][:, -1, :].float().cpu().numpy()
        post[sl] = cache["mlp_post"][:, -1, :].float().cpu().numpy()
        logits[sl] = out.float().cpu().numpy()
    shape = (n,) * k
    return {
        "pre": pre.reshape(shape + (d_mlp,)),
        "post": post.reshape(shape + (d_mlp,)),
        "logits": logits.reshape(shape + (d_n,)),
    }


def logit_composition_power(logits: np.ndarray, group: AbelianGroup, k: int) -> float:
    """Fraction of logit power that depends on the inputs only through the product.

    Takes the GFT over the k input axes *and* over the output-logit axis, then
    measures the power on bins (r, r, ..., r; r), which are exactly the terms of
    the form chi_r(g_1...g_k * c^-1) -- the 'answer' structure.

    The logits are centered over *both* the input axes and the class axis. The
    class-axis centering matters: a component that is constant across classes
    shifts every logit equally and so cannot change an argmax, but it still lands
    in the denominator. Long training with weight decay grows exactly such a
    component, which otherwise drives this fraction to ~0 on models that are at
    100% accuracy and demonstrably still computing the product.
    """
    n = group.order
    axes = tuple(range(k + 1))
    centered = logits - logits.mean(axis=tuple(range(k)), keepdims=True)
    centered = centered - centered.mean(axis=k, keepdims=True)
    spec = np.abs(gft(centered, group, axes=axes)) ** 2
    spec = spec / spec.sum()
    inv = _inverse_element(group)
    total = 0.0
    for r in range(1, n):
        total += spec[(r,) * k + (inv[r],)]
    return float(total)
