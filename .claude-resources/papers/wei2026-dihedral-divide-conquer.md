# Wei & McCracken et al. 2026 — Deep Neural Networks Divide and Conquer Dihedral Multiplication
**arXiv**: not listed in the PDF (ICML 2026, PMLR 306). Authors: Wei*, McCracken*, Moisescu-Pareja, Wiltzer, Precup, Rish, Love.
**Raw**: `.claude-resources/papers-raw/dihedral-short copy.pdf`
**Relevance to this project**: The methodological template for the "how does it do it?" half of our experiment. It is k=2 only, but it gives us the exact analysis pipeline — GFT of neuron preactivations → cluster neurons by dominant irrep → PCA the cluster → read off a Cayley graph — plus quantitative scores to validate that reading. Their cyclic-group predecessor (McCracken et al. 2025b) is the abelian case we start from, so their claims should specialize directly to our C_n at k=2 and give us a baseline to check whether k=3 changes the mechanism.

## Key idea
Both MLPs and transformers universally learn the **same divide-and-conquer algorithm** for group multiplication, at three levels of abstraction: (1) individual neurons activate on **cosets or approximate cosets**; (2) clusters of neurons form **neural representations that are Cayley graphs**, each solving a smaller subproblem; (3) the global algorithm **linearly combines** these subproblem outputs at the logits so the correct answer is uniquely argmax. Crucially only **O(log n)** such representations are learned.

## Relevant Technical Details
- **Coset vs. approximate coset**: when a learned frequency f is well-aligned with the group (gcd(f, n) ≠ 1), neuron response is constant on genuine coset blocks. When gcd(f, n) = 1 no exact partition exists and every element is its own coset — they call that pattern an *approximate coset*.
- **Step size** d := f/gcd(f,n) (mod n/gcd(f,n)), modular inverse; used to **remap** ("frequency normalization") g(d·x) = h(x) so that a frequency-f sinusoid collapses onto its coset classes and the structure becomes visible.
- **Neuron model**: preactivations fit by a single *coupled first-order* sinusoid at the dominant frequency over the full (a,b) grid, with half-indicators I_a, I_b splitting rotations from reflections — deliberately *not* a per-quadrant fit, which would over-parameterize and hide the global structure. (For an abelian group there are no reflections, so this collapses to the plain single-frequency sinusoid in a and b — that's our case.)
- **Neuron clustering**: identify units whose GFT concentrates on the same irrep; build a 2n × 2n preactivation matrix per neuron over all (a,b), flatten, stack into a |cluster_f| × (2n)² matrix, PCA, project all (2n)² data points onto PCs. Data in the same joint equivalence class collapse to the same coordinate when true cosets are learned.
- **Phase relations**: within a cluster, A_sum = (φ^(a)_− + φ^(a)_+) and B_dif = (φ^(b)_− − φ^(b)_+) concentrate to constants; mapping them to a reflection index recovers the cluster's generators.
- **Counting**: dihedral D_n admits (n+1)/2 + (3/4)(1+(−1)^n) possible neuron classes.

## Method summary
Train 1- and 2-layer MLPs (512 ReLU/layer, separate embeddings for left and right factor) and 1- and 2-layer transformers to 100% test accuracy on D_n multiplication, n ∈ {18,19}, over 1000 seeds. **Transformer setup is nearly ours**: cast multiplication as a length-2 language-modeling task — given tokens (a,b), predict token a·b — with a single shared token embedding, positional embeddings, and residual connections. Then run the GFT → cluster → PCA pipeline and validate the Cayley-graph reading with three graph-theoretic tests: (i) coset clustering score + disjointness, (ii) cyclic subgroup traces (Spearman |ρ| between step index and cumulative polar angle, count self-intersections), (iii) global generation via alternating closure under the recovered a- and b-generators.

## Numbers we care about
- Sinusoid fit quality: **R²_avg = 0.9988** across architectures (App. D.1, Table 5).
- Phase concentration ≥ 0.999 threshold met in **99.81%** of runs on average; other conventions essentially absent (A_dif 0.00%, B_sum 0.03%). When both A_sum and B_dif pass, they recover the **same** reflection generator in **100%** of cases.
- Table 1 (1k seeds, n=18) — **the numbers to beat/compare for our PCA validation**:
  | Arch | s_cluster | Disjointness |
  |---|---|---|
  | MLP | 0.993 ± 0.001 | 0.999 ± 0.001 |
  | Transformer | 0.974 ± 0.071 | 0.977 ± 0.082 |
- Cyclic traces: |ρ| = **0.9999 ± 0.0001**, self-intersections **0.0031 ± 0.0072**; nested closure reaches **100%** of vertices. Index-permuted control: |ρ| = 0.0667 ± 0.0099, self-intersections 25.41 ± 18.47 — **use this shuffle control**.
- Frequency preference: on D_18, MLPs learn frequency 6 in **87.7%** of runs; smaller Cayley graphs preferred over full-size ones. Reflection generators are ~uniformly distributed across seeds (Fig. 5).
- **O(log n) scaling of number of representations** (Fig. 6, D_2 → D_512), fit a + b·log n:
  - Transformer: a = 1.79, b = 0.726, R² = 0.993
  - MLP: a = 2.9, b = 0.896, R² = 0.968
  → transformers use **fewer** representations than MLPs.
- Fig. 7 worked example (D_15, a=0, b=15): six D_3 and ten D_5 subproblems; the D_3 rep puts max mass on {15,18,21,24,27}, the D_5 rep on {15,20,25}; intersection = {15} = the answer.

## Notes / caveats
- **Dihedral is non-abelian** — the reflection/rotation split, the half-indicators, and the 4-quadrant multiplication rules are all artifacts of that. For our abelian setup, the relevant specialization is their cyclic predecessor (McCracken et al. 2025b): one generator, no sign irrep, no reflection phase bookkeeping.
- Transformer solutions are consistently **noisier and lower-rank** than MLP ones (see Table 1 std devs). With ≥2 layers a transformer can learn the "sign" representation in layer 1 and use it in layer 2 to augment reps that lack a reflection generator — a shortcut that changes what layer 1 looks like. **Relevant to us**: 1-layer has no such second-stage repair, which is part of why 1 layer is the cleaner mechanistic setting.
- New local-minimum type not present in modular addition: a neural representation whose Cayley graph has < 4 generators and cannot span the group. Does not arise in the modular-addition/abelian case, since one generator always suffices.
- Everything relies on the GFT being available to identify neuron behavior — fine for us, no such tool exists for natural data.
- All results are **k=2 only** (a single multiplication). Whether the divide-and-conquer picture survives at k=3 is exactly our open question; the paper's own future-work section flags mixtures and superposition of *representations* (not just neurons) as unexplored.
- Related: [[marchetti-kunin2026-sequential-group-composition]] (theory for general k), [[liu2023-transformers-shortcuts-automata]] (long-sequence depth limits).
