"""Finite groups given by a Cayley table, abelian or not.

`groups.AbelianGroup` covers the direct-products-of-cyclics case and carries its
own (one-dimensional) character machinery. Once non-abelian groups enter, irreps
stop being characters and the analysis has to go through isotypic projections
instead, so this module drops down to the most general description available: a
Cayley table plus a numerically computed character table.

The character table is not hardcoded per group. Conjugacy classes are read off
the conjugation table, the class-algebra structure constants a_{ijk} give the
commuting matrices A_i (with (A_i)_{jk} = a_{ijk}), and their common
eigenvectors are the central characters omega_i(rho) = |C_i| chi_rho(g_i)/d_rho
-- Burnside's method, as used by Dixon 1967. Everything is verified against the
orthogonality relations before it is handed back, so a silent numerical failure
turns into an exception rather than a wrong figure.

Elements are indexed 0..n-1 with 0 the identity, matching `groups.AbelianGroup`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class FiniteGroup:
    """A finite group described by its Cayley table.

    ``cayley[a, b]`` is the index of ``a * b``. Element 0 must be the identity.
    ``element_names`` is cosmetic.
    """

    name: str
    cayley: np.ndarray
    element_names: tuple[str, ...] = field(default=(), repr=False)

    def __post_init__(self):
        c = np.asarray(self.cayley)
        n = c.shape[0]
        if c.shape != (n, n):
            raise ValueError(f"cayley table must be square, got {c.shape}")
        if not (c[0] == np.arange(n)).all() or not (c[:, 0] == np.arange(n)).all():
            raise ValueError("element 0 must be the identity")
        # Latin square property: necessary, and enough of a check that we did not
        # fumble a construction.
        if not all(len(np.unique(row)) == n for row in c):
            raise ValueError("cayley table rows are not permutations")

    @property
    def order(self) -> int:
        return int(self.cayley.shape[0])

    @property
    def abelian(self) -> bool:
        return bool((self.cayley == self.cayley.T).all())

    @cached_property
    def inverse(self) -> np.ndarray:
        """``inverse[g]`` is the index of ``g^{-1}``."""
        return np.argmax(self.cayley == 0, axis=1)

    def compose(self, elements: np.ndarray) -> np.ndarray:
        """Compose along the last axis, left to right: g_1 * g_2 * ... * g_k."""
        e = np.asarray(elements)
        out = e[..., 0]
        for j in range(1, e.shape[-1]):
            out = self.cayley[out, e[..., j]]
        return out

    # --- conjugacy ---------------------------------------------------------

    @cached_property
    def conjugation(self) -> np.ndarray:
        """``conjugation[g, x] = g x g^{-1}``."""
        n = self.order
        return self.cayley[self.cayley[np.arange(n)[:, None], np.arange(n)[None, :]],
                           self.inverse[:, None]]

    @cached_property
    def classes(self) -> list[np.ndarray]:
        """Conjugacy classes as arrays of element indices, identity class first."""
        seen = np.zeros(self.order, dtype=bool)
        out = []
        for x in range(self.order):
            if seen[x]:
                continue
            cls = np.unique(self.conjugation[:, x])
            seen[cls] = True
            out.append(cls)
        return out

    @cached_property
    def class_of(self) -> np.ndarray:
        """``class_of[g]`` is the index of g's conjugacy class."""
        out = np.empty(self.order, dtype=np.int64)
        for i, cls in enumerate(self.classes):
            out[cls] = i
        return out

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def commuting_fraction(self) -> float:
        """P(xy = yx) for x, y uniform -- equal to k(G)/|G|.

        Load-bearing in exp06: a model that cannot tell two input slots apart has
        to give one answer per unordered pair, so it is right on every commuting
        pair and on half of the rest.
        """
        return self.n_classes / self.order

    # --- representation theory --------------------------------------------

    @cached_property
    def _char_table(self) -> tuple[np.ndarray, np.ndarray]:
        """(characters on class representatives, irrep dimensions)."""
        return _character_table(self)

    @property
    def class_characters(self) -> np.ndarray:
        """(n_irreps, n_classes) complex character table."""
        return self._char_table[0]

    @property
    def irrep_dims(self) -> np.ndarray:
        """(n_irreps,) integer dimensions."""
        return self._char_table[1]

    @cached_property
    def characters(self) -> np.ndarray:
        """(n_irreps, order) characters as functions on the group.

        Same shape and meaning as ``AbelianGroup.characters()``; for an abelian
        group the two agree up to the ordering of the irreps.
        """
        return self.class_characters[:, self.class_of]

    def isotypic_projectors(self) -> np.ndarray:
        """(n_irreps, order, order) projectors onto the isotypic components of L^2(G).

        ``(P_rho f)(x) = (d_rho/|G|) sum_g chi_rho(g) f(x g^{-1})``, which in
        matrix form is ``P_rho[x, y] = (d_rho/|G|) chi_rho(y^{-1} x)``. These are
        orthogonal projections summing to the identity, so they split any signal
        on G into per-irrep power without reference to a basis -- the non-abelian
        replacement for "power at frequency r". For an abelian group each
        component is one-dimensional and this *is* the per-frequency power.
        """
        n = self.order
        arg = self.cayley[self.inverse[:, None], np.arange(n)[None, :]]   # [y, x] -> y^{-1} x
        chi = self.characters[:, arg.T]                                   # (irrep, x, y)
        return chi * (self.irrep_dims[:, None, None] / n)

    def irrep_labels(self) -> list[str]:
        """Short per-irrep names like ``1a``, ``1b``, ``2a`` (dimension + letter)."""
        counts: dict[int, int] = {}
        out = []
        for d in self.irrep_dims:
            d = int(d)
            counts[d] = counts.get(d, 0) + 1
            out.append(f"{d}{chr(ord('a') + counts[d] - 1)}")
        return out

    def __repr__(self) -> str:
        kind = "abelian" if self.abelian else "non-abelian"
        return f"FiniteGroup({self.name}, order={self.order}, {kind})"


# --------------------------------------------------------------------------
# character table
# --------------------------------------------------------------------------

def _class_algebra(G: FiniteGroup) -> np.ndarray:
    """Structure constants ``a[i, j, k]``: C_i C_j = sum_k a[i,j,k] C_k."""
    r = G.n_classes
    sizes = np.array([len(c) for c in G.classes], dtype=np.float64)
    a = np.zeros((r, r, r), dtype=np.float64)
    for i, Ci in enumerate(G.classes):
        prod = G.cayley[Ci]                                    # (|C_i|, |G|)
        for j, Cj in enumerate(G.classes):
            hits = prod[:, Cj].ravel()
            # each product lands in some class; count per class, then divide by
            # the class size to get the coefficient of that class *sum*
            a[i, j] = np.bincount(G.class_of[hits], minlength=r) / sizes
    return a


def _character_table(G: FiniteGroup, tries: int = 12) -> tuple[np.ndarray, np.ndarray]:
    a = _class_algebra(G)
    r = G.n_classes
    sizes = np.array([len(c) for c in G.classes], dtype=np.float64)
    rng = np.random.default_rng(0)

    for _ in range(tries):
        coef = rng.normal(size=r)
        M = np.tensordot(coef, a, axes=(0, 0))          # sum_i coef_i A_i, (A_i)_{jk} = a_{ijk}
        vals, vecs = np.linalg.eig(M)
        if len(np.unique(np.round(vals, 8))) < r:
            continue                                     # degenerate draw, retry

        omega = (vecs / vecs[0][None, :]).T               # (n_irreps, n_classes), omega(C_1) = 1
        dims = np.sqrt(G.order / (np.abs(omega) ** 2 / sizes).sum(axis=1)).real
        if np.abs(dims - np.round(dims)).max() > 1e-6:
            continue
        dims = np.round(dims).astype(np.int64)
        chars = omega * dims[:, None] / sizes[None, :]

        # trivial irrep first (it is the only one summing to |G| over the group),
        # then by dimension
        mass = (chars.real * sizes[None, :]).sum(axis=1)
        order = np.lexsort((-mass, dims))
        chars, dims = chars[order], dims[order]
        real = np.abs(chars.imag) < 1e-9
        chars[real] = chars[real].real
        _verify(G, chars, dims)
        return chars, dims

    raise RuntimeError(f"could not diagonalize the class algebra of {G.name} in {tries} tries")


def _verify(G: FiniteGroup, chars: np.ndarray, dims: np.ndarray, tol: float = 1e-6):
    sizes = np.array([len(c) for c in G.classes], dtype=np.float64)
    if int((dims ** 2).sum()) != G.order:
        raise RuntimeError(f"{G.name}: sum of squared irrep dims {int((dims**2).sum())} != {G.order}")
    if not np.allclose(chars[:, 0], dims, atol=tol):
        raise RuntimeError(f"{G.name}: chi(e) does not match the irrep dimensions")
    gram = (chars * sizes[None, :]) @ chars.conj().T / G.order
    if not np.allclose(gram, np.eye(G.n_classes), atol=tol):
        raise RuntimeError(f"{G.name}: characters fail row orthogonality "
                           f"(max dev {np.abs(gram - np.eye(G.n_classes)).max():.2e})")


# --------------------------------------------------------------------------
# constructors
# --------------------------------------------------------------------------

def from_elements(name, elements, mul, identity) -> FiniteGroup:
    """Build from an explicit element list, a product function and the identity.

    ``elements`` is reordered so the identity comes first.
    """
    els = [identity] + [e for e in elements if e != identity]
    index = {e: i for i, e in enumerate(els)}
    n = len(els)
    cayley = np.empty((n, n), dtype=np.int64)
    for i, x in enumerate(els):
        for j, y in enumerate(els):
            cayley[i, j] = index[mul(x, y)]
    return FiniteGroup(name=name, cayley=cayley, element_names=tuple(str(e) for e in els))


def cyclic(m: int) -> FiniteGroup:
    c = (np.arange(m)[:, None] + np.arange(m)[None, :]) % m
    return FiniteGroup(name=f"C{m}", cayley=c,
                       element_names=tuple(str(i) for i in range(m)))


def abelian_product(*orders: int) -> FiniteGroup:
    """Direct product of cyclic groups, C_{o_1} x ... x C_{o_r}."""
    digits = list(itertools.product(*(range(o) for o in orders)))
    mul = lambda x, y: tuple((p + q) % o for p, q, o in zip(x, y, orders))
    name = "x".join(f"C{o}" for o in orders)
    return from_elements(name, digits, mul, (0,) * len(orders))


def dihedral(m: int) -> FiniteGroup:
    """D_m, the symmetry group of the regular m-gon -- **order 2m**.

    Elements are (a, b) meaning r^a s^b, with s r s = r^{-1}, so
    (a, b) * (c, d) = (a + (-1)^b c mod m, b + d mod 2).
    """
    els = list(itertools.product(range(m), range(2)))
    mul = lambda x, y: ((x[0] + (-1) ** x[1] * y[0]) % m, (x[1] + y[1]) % 2)
    return from_elements(f"D{m}", els, mul, (0, 0))


def _perm_mul(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    """(x*y)(i) = x(y(i)) -- functional composition, so the group acts on the left."""
    return tuple(x[y[i]] for i in range(len(x)))


def _parity(p: tuple[int, ...]) -> int:
    seen = [False] * len(p)
    par = 0
    for i in range(len(p)):
        if seen[i]:
            continue
        j, ln = i, 0
        while not seen[j]:
            seen[j] = True
            j = p[j]
            ln += 1
        par += ln - 1
    return par % 2


def symmetric(m: int) -> FiniteGroup:
    els = list(itertools.permutations(range(m)))
    return from_elements(f"S{m}", els, _perm_mul, tuple(range(m)))


def alternating(m: int) -> FiniteGroup:
    """A_m, the even permutations of m letters -- **order m!/2**."""
    els = [p for p in itertools.permutations(range(m)) if _parity(p) == 0]
    return from_elements(f"A{m}", els, _perm_mul, tuple(range(m)))


def quaternion() -> FiniteGroup:
    """Q8 = {+-1, +-i, +-j, +-k}."""
    tbl = {("1", "1"): ("1", 1), ("1", "i"): ("i", 1), ("1", "j"): ("j", 1), ("1", "k"): ("k", 1),
           ("i", "1"): ("i", 1), ("i", "i"): ("1", -1), ("i", "j"): ("k", 1), ("i", "k"): ("j", -1),
           ("j", "1"): ("j", 1), ("j", "i"): ("k", -1), ("j", "j"): ("1", -1), ("j", "k"): ("i", 1),
           ("k", "1"): ("k", 1), ("k", "i"): ("j", 1), ("k", "j"): ("i", -1), ("k", "k"): ("1", -1)}
    els = [(s, u) for s in (1, -1) for u in ("1", "i", "j", "k")]

    def mul(x, y):
        u, s = tbl[(x[1], y[1])]
        return (x[0] * y[0] * s, u)

    return from_elements("Q8", els, mul, (1, "1"))


def from_spec(spec: str) -> FiniteGroup:
    """Parse a group spec: ``"C59"``, ``"C5xC5"``, ``"C2^4"``, ``"D5"``, ``"A5"``,
    ``"S4"``, ``"Q8"``. Dihedral and alternating use the standard index
    convention, so ``D5`` has order 10 and ``A5`` has order 60.
    """
    s = spec.strip()
    if s == "Q8":
        return quaternion()
    if len(s) > 1 and s[1:].isdigit() and s[0] in "DAS":
        return {"D": dihedral, "A": alternating, "S": symmetric}[s[0]](int(s[1:]))

    orders: list[int] = []
    for part in s.split("x"):
        part = part.strip().lstrip("C")
        if "^" in part:
            base, rank = part.split("^")
            orders.extend([int(base)] * int(rank))
        else:
            orders.append(int(part))
    if len(orders) == 1:
        return cyclic(orders[0])
    return abelian_product(*orders)
