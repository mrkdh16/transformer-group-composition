# Paper index

Summaries live here; source PDFs in `../papers-raw/`.

| file | topic | used for |
|---|---|---|
| marchetti-kunin2026-sequential-group-composition.md | sequential group composition, irrep learning order, width vs. depth | defines our exact task; predicts irrep learning order and staircase loss; width bound H ≥ (k+1)2^(k−1)⌊\|G\|/2⌋ for cyclic G — the k=2 vs k=3 scaling test |
| wei2026-dihedral-divide-conquer.md | coset/Cayley-graph mechanism in MLPs and transformers | analysis pipeline for the "how does it do it?" half: GFT → cluster neurons by irrep → PCA → Cayley graph, plus s_cluster / disjointness / shuffle-control baselines |
| liu2023-transformers-shortcuts-automata.md | shallow-transformer shortcuts to semiautomata, Krohn-Rhodes | expressivity license for 1 layer (abelian ⇒ solvable ⇒ constant-depth shortcut exists); depth-vs-accuracy baseline; warns training is unstable and shortcuts are OOD-brittle |

## Quick cross-reference

- **Can a 1-layer transformer do it at all?** → liu2023 (Thm 2: yes for solvable, hence all abelian G)
- **What should it learn, and in what order?** → marchetti-kunin2026 (Eq. 13 irrep ordering, Eq. 15 loss floor)
- **How wide does it need to be, as a function of k?** → marchetti-kunin2026 (Eq. 18 / cyclic specialization)
- **How do I show what it actually learned?** → wei2026 (GFT + clustering + PCA + graph-theoretic validation)
- **Why is k=3 the interesting jump?** → marchetti-kunin2026 §5 (associativity, depth beats width) + liu2023 (composition-of-transformations shortcut)
