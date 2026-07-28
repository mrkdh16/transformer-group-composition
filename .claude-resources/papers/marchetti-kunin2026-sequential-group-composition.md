# Marchetti & Kunin et al. 2026 — Sequential Group Composition: A Window into the Mechanics of Deep Learning
**arXiv**: 2602.03655v2 (ICML 2026, PMLR 306). Authors: Marchetti*, Kunin*, Myers, Acosta, Miolane.
**Raw**: `.claude-resources/papers-raw/seq-group-short copy.pdf`
**Relevance to this project**: This *is* our task, formalized. They define exactly the map (g_1,…,g_k) ↦ g_1···g_k, use an orbit-based encoding in R^|G| per element (our X columns), and study both k=2 and general k. Gives us (a) the predicted learning order of irreps, (b) hard width lower bounds as a function of k, (c) the argument for why depth/attention should help at k=3 but barely at k=2. Primary theory reference for the abelian (cyclic) starting point.

## Key idea
Networks learn group composition by decomposing the task into the **irreducible representations (irreps)** of G and acquiring them **one at a time**, in a greedy order set by the Fourier statistics of the encoding vector. Two-layer networks try to compose all k elements at once and need width exponential in k; depth (RNN / deep MLP / transformer) exploits **associativity** to compose pairwise and escape that exponential.

## Relevant Technical Details
- **Encoding (matches our X)**: fix x ∈ R^|G|, encode g as x_g := λ(g)^T x where λ is the left regular representation. x = e_1 recovers one-hot. Input is the concatenation x_g = (x_{g_1},…,x_{g_k}) ∈ R^{k|G|} — i.e. an |G| × k matrix, exactly our n × k layout with n = |G|.
- **Target**: regress x_{g_1···g_k} (MSE), not cross-entropy over logits.
- **Group Fourier transform**: x̂[ρ] = Σ_g ρ(g)† x[g]; power ‖x̂[ρ]‖²_ρ with ⟨A,B⟩_ρ = n_ρ Tr(A†B); Plancherel ‖x‖² = (1/|G|) Σ_ρ ‖x̂[ρ]‖²_ρ. For G = C_p this is the ordinary DFT and all irreps are 1-D (our abelian case: n_ρ = 1 everywhere).
- **Assumptions on x**: mean-centered (x̂[ρ_triv] = ⟨x,1⟩ = 0); x̂[ρ] invertible or zero; the utility values distinct. **One-hot violates mean-centering** — see caveats.
- **Task is provably nonlinear** (Lemma 3.5): no linear map R^{k|G|} → R^{|G|} sends x_g to x_{g_1···g_k} for nontrivial mean-centered x. So a 1-layer attention-only model with no nonlinearity cannot do it; the nonlinearity has to come from softmax/MLP.
- **AGF (Alternating Gradient Flow)** dynamics at vanishing init: alternating *utility maximization* (dormant neurons compete to align with the residual, plateau) and *cost minimization* (activated neurons collapse the loss, sharp drop) → staircase loss curves.

## Method summary
1. Two-layer net f = W_out σ(W_in x_g) with σ a monic origin-passing degree-k polynomial; analyze in the α → 0 vanishing-initialization limit under AGF.
2. Decompose each neuron into a **sigma-pi-sigma** interaction term f^(×) (the product over all k inputs — the useful part) and a residue f^(+) (extraneous, must be cancelled by coordinating many neurons).
3. Thm 4.1 (utility max): a single neuron's maximizer concentrates on one irrep pair {ρ*, ρ̄*}, with u_j[g] = Re Tr(ρ*(g)s_j), w[g] = Re Tr(ρ*(g)s_w).
4. Thm 4.3 (cost min): with enough aligned neurons the residue is exactly cancelled and the group implements the ρ*-component of the true map; induct to get irreps learned in order.
5. Depth constructions (constructive, not dynamical): RNN composes left-to-right in k steps; depth-log k MLP composes a balanced binary tree in parallel.

## Numbers we care about
- **Irrep selection order** (Eq. 13): ρ* = argmax_ρ ‖x̂[ρ]‖_op^{k+1} / (C_ρ n_ρ)^{k−1}, with C_ρ = 1 if ρ real else 2. → systematic bias toward **low-dimensional irreps, amplified as k grows**. For one-hot encoding ‖x̂[ρ]‖_op = 1 ∀ρ, so the ordering is driven purely by n_ρ and C_ρ. **For abelian G all n_ρ = 1, so at k=2 the ordering is nearly degenerate** — expect frequencies to be learned in an order set by tie-breaking / encoding statistics, and the k=3 ordering to be only slightly more separated. The strong version of the effect needs non-abelian G or larger k.
- **Two-layer width lower bound** (Eq. 18): H ≥ (k+1) 2^k Σ_{ρ ∈ J(G)} n_ρ^{k+1}. **Cyclic case: H ≥ (k+1) 2^{k−1} ⌊|G|/2⌋.** For C_p with p=59: k=2 → H ≥ 3·2·29 = 174; k=3 → H ≥ 4·4·29 = 464. This is the number to check our width against.
- **Loss floor per AGF step** (Eq. 15): L(Θ_{A_t}) ≥ ½‖x‖² − (C_{ρ*}/|G|)‖x̂[ρ*]‖²_{ρ*} — predicts the height of each staircase plateau.
- **Depth beats width**: RNN needs H = O(Σ_ρ n_ρ³) = O(|G|^{3/2}), **constant in k**; deep MLP same width in log k layers.
- Fig. 4: 2205 runs, cyclic group, 21 group sizes × 21 widths × 5 sequence lengths; empirical transition tracks the H ≥ (k+1)2^{k−1}⌊|G|/2⌋ line.
- Fig. 3: staircase loss + power spectrum for Cyclic, Cyclic product (C_n × C_n), Dihedral, Octahedral, Alternating — the abelian panels are our direct comparison.
- Fig. 5: RNN on C_n × C_n — W_out specializes to irrep-aligned modes, W_mix becomes approximately block-diagonal by irrep (epochs 50/100/500).

## Notes / caveats
- **The one-hot encoding is not mean-centered.** Their theory assumes x̂[ρ_triv] = 0. With one-hot columns in our X, the trivial irrep carries energy and there is no bias term in their model. If we want to compare against their predicted ordering we should either mean-center the encoding or account for the trivial component separately.
- Their setting is **MSE regression onto the encoding of the answer**, not softmax classification over |G| logits. Our "read the last column of the output" setup is closer to their regression if we train with MSE onto x_{g_1···g_k}; if we use cross-entropy the AGF predictions transfer only loosely.
- Depth results (§5) are **constructive only** — they show efficient solutions exist, not that SGD finds them. Explicitly listed as a limitation. Fig. 5 is partial empirical evidence for the RNN case.
- §5.3 on transformers is a **discussion section, not a result**: they defer to [[liu2023-transformers-shortcuts-automata]] and note the open question of when training biases transformers toward algebraic shortcuts vs. sequential/parallel composition. This is precisely the gap our 1-layer experiment sits in.
- Theory is at vanishing initialization with polynomial activations, full-batch, MSE. Standard init + ReLU/GELU + Adam is outside the analyzed regime.
- Related: [[wei2026-dihedral-divide-conquer]] (mechanism at k=2, empirical), [[liu2023-transformers-shortcuts-automata]] (depth/expressivity for long sequences).
