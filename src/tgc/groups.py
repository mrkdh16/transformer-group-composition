"""Finite abelian groups, represented by their Cayley tables.

Elements are indexed 0..n-1 with 0 the identity. A group is fully specified for
our purposes by its Cayley table, so everything downstream (data generation,
Fourier analysis) only needs that plus the list of irrep characters.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AbelianGroup:
    """A finite abelian group given as a direct product of cyclic factors.

    ``factors`` is the list of cyclic orders, e.g. ``(59,)`` for C_59 or
    ``(5, 5)`` for C_5 x C_5. Element i corresponds to the mixed-radix digits
    of i with respect to ``factors``.
    """

    name: str
    factors: tuple[int, ...]

    @property
    def order(self) -> int:
        return int(np.prod(self.factors))

    @property
    def digits(self) -> np.ndarray:
        """(order, n_factors) array of the mixed-radix digits of each element."""
        return np.array(list(itertools.product(*(range(f) for f in self.factors))), dtype=np.int64)

    @property
    def cayley(self) -> np.ndarray:
        """(order, order) table with ``cayley[a, b] = a * b``."""
        d = self.digits
        summed = (d[:, None, :] + d[None, :, :]) % np.array(self.factors)
        return self._digits_to_index(summed)

    def _digits_to_index(self, d: np.ndarray) -> np.ndarray:
        """Invert ``digits``: mixed-radix digits -> element index."""
        strides = np.append(np.cumprod(self.factors[::-1])[::-1][1:], 1)
        return (d * strides).sum(axis=-1)

    def compose(self, elements: np.ndarray) -> np.ndarray:
        """Compose along the last axis. ``elements`` is (..., k) of indices."""
        d = self.digits[elements]                      # (..., k, n_factors)
        summed = d.sum(axis=-2) % np.array(self.factors)
        return self._digits_to_index(summed)

    def characters(self) -> np.ndarray:
        """(order, order) complex matrix of irreducible characters.

        Row ``r`` is the irrep indexed by the mixed-radix digits of ``r``;
        entry ``[r, g] = exp(2*pi*i * sum_j r_j g_j / factors_j)``. All irreps of
        an abelian group are one-dimensional, so these characters *are* the
        irreps, and this matrix is the group Fourier transform basis.
        """
        d = self.digits.astype(np.float64)             # (order, n_factors)
        phase = (d[:, None, :] * d[None, :, :] / np.array(self.factors)).sum(axis=-1)
        return np.exp(2j * np.pi * phase)

    def irrep_labels(self) -> list[tuple[int, ...]]:
        """Human-readable label per irrep, matching the rows of ``characters``."""
        return [tuple(int(x) for x in row) for row in self.digits]

    def __repr__(self) -> str:
        return f"AbelianGroup({self.name}, order={self.order})"


def cyclic(n: int) -> AbelianGroup:
    return AbelianGroup(name=f"C{n}", factors=(n,))


def product(*orders: int) -> AbelianGroup:
    return AbelianGroup(name="x".join(f"C{o}" for o in orders), factors=tuple(orders))


def elementary_abelian(p: int, rank: int) -> AbelianGroup:
    return AbelianGroup(name=f"C{p}^{rank}", factors=(p,) * rank)


def from_spec(spec: str) -> AbelianGroup:
    """Parse a group spec: ``"C59"``, ``"C5xC5"``, ``"C2^4"``."""
    parts = spec.split("x")
    orders: list[int] = []
    for part in parts:
        part = part.strip().lstrip("C")
        if "^" in part:
            base, rank = part.split("^")
            orders.extend([int(base)] * int(rank))
        else:
            orders.append(int(part))
    if len(orders) == 1:
        return cyclic(orders[0])
    if len(set(orders)) == 1:
        return elementary_abelian(orders[0], len(orders))
    return product(*orders)
