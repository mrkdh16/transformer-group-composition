# transformer-group-composition

## Research question

Can a **1-layer transformer** perform group composition, and if so, **by what mechanism**? This is the starting point; further directions branch from here.

## Experiment specification

- **Task**: given k elements of a finite group G, predict their composition g_1 · g_2 · … · g_k.
- **Input**: X is **n × k**, where n = |G| (number of group elements) and k = number of elements to compose. Column j encodes g_j; row index runs over group elements.
- **Readout**: take the **last column of the output** as the network's prediction of the composition.
- **k**: start with **k = 2**, then **k = 3**.
- **Groups**: **abelian only** for now, so positional encoding is not a concern (composition is order-insensitive, so the model may be permutation-invariant across columns without loss).
- **Model**: 1 layer, transformer.

### Design notes

- Because G is abelian, the target is invariant to column order — this is what lets us drop positional encodings. Revisit the moment a non-abelian group enters.
- Only the last column is supervised, so there is one target per input tuple. The input space is n^k.
- Attention masking is not load-bearing at k=2,3: the last position sees every column under either causal or bidirectional attention. Pick one and record which.

## Reference material

`.claude-resources/papers/index.md` — summarized papers with a lookup table. Three key results to keep in hand:

- **Expressivity**: abelian ⇒ solvable ⇒ constant-depth transformer shortcuts provably exist (`liu2023-transformers-shortcuts-automata.md`, Thm 2). One layer is not obviously insufficient.
- **What/what order**: networks acquire the task one irrep at a time, ordered by the Fourier statistics of the encoding; for cyclic G a two-layer MLP needs width H ≥ (k+1)2^(k−1)⌊|G|/2⌋, so the k=2 → k=3 width jump is a concrete prediction to test (`marchetti-kunin2026-sequential-group-composition.md`).
- **How to analyze**: group Fourier transform of neuron preactivations → cluster neurons by dominant irrep → PCA the cluster → read off structure, validated against a label-shuffle control (`wei2026-dihedral-divide-conquer.md`).

## Environment

Python ≥3.13, `uv`-managed. Deps: torch, numpy, scipy, matplotlib, jupyter, and `flab` (github.com/the-feature-lab/flab). Interpreter at `.venv/bin/python`.
