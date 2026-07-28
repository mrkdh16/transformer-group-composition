"""Dataset construction for the group composition task.

The input for one example is the n x k matrix X whose j-th column is the one-hot
encoding of g_j. The target is the index of g_1 * ... * g_k.

For the group sizes and k we care about, the full input space n^k is small enough
to enumerate, so we build it exhaustively and split. That keeps train/test a true
partition of the task rather than a sample of it, which matters for reading
held-out accuracy as evidence of generalization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .groups import AbelianGroup


@dataclass
class CompositionData:
    group: AbelianGroup
    k: int
    train_idx: torch.Tensor   # (n_train, k) int64 element indices
    train_y: torch.Tensor     # (n_train,)   int64 target index
    test_idx: torch.Tensor
    test_y: torch.Tensor

    @property
    def n(self) -> int:
        return self.group.order

    def onehot(self, idx: torch.Tensor) -> torch.Tensor:
        """(batch, k) indices -> (batch, n, k) one-hot matrix X, columns = elements."""
        x = torch.zeros(idx.shape[0], self.n, self.k, device=idx.device)
        x.scatter_(1, idx.unsqueeze(1), 1.0)
        return x

    def summary(self) -> str:
        total = len(self.train_y) + len(self.test_y)
        frac = len(self.train_y) / total
        return (
            f"{self.group.name} (n={self.n}), k={self.k}: "
            f"{total} tuples, {len(self.train_y)} train ({frac:.0%}) / {len(self.test_y)} test"
        )


def build(
    group: AbelianGroup,
    k: int,
    train_frac: float = 0.8,
    seed: int = 0,
    max_tuples: int | None = 2_000_000,
    device: torch.device | str = "cpu",
) -> CompositionData:
    """Enumerate all n^k input tuples, compute targets, and split.

    If n^k exceeds ``max_tuples`` the input space is subsampled uniformly without
    replacement instead of enumerated; ``train_frac`` then applies to the sample.
    """
    n = group.order
    total = n**k

    rng = np.random.default_rng(seed)
    if max_tuples is not None and total > max_tuples:
        flat = rng.choice(total, size=max_tuples, replace=False)
    else:
        flat = np.arange(total)

    # Decode flat index -> k element indices (base-n digits, column 0 = g_1).
    tuples = np.stack([(flat // n**(k - 1 - j)) % n for j in range(k)], axis=1)
    targets = group.compose(tuples)

    perm = rng.permutation(len(tuples))
    n_train = int(round(train_frac * len(tuples)))
    tr, te = perm[:n_train], perm[n_train:]

    as_t = lambda a: torch.as_tensor(a, dtype=torch.long, device=device)
    return CompositionData(
        group=group,
        k=k,
        train_idx=as_t(tuples[tr]),
        train_y=as_t(targets[tr]),
        test_idx=as_t(tuples[te]),
        test_y=as_t(targets[te]),
    )
