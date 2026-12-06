# Vector Symbolic Architectures (VSA / HDC) and Tensor Product Representations (TPR) as latent algebras for stage A

Notes compiled 2026-12-06. Scope: binding algebras, multi-step composition, learning with neural encoders, brain and memory links, and a concrete comparison with the stage-A candidate, the Differentiable Chebyshev Homomorphic Autoencoder (DCHA). The DCHA latent is C channels x (N+1)=9 Chebyshev coefficients with sum|z_k| <= 1-eps per channel, and Op(x1,x2) maps to z1 o z2.

Convention: "Stage-A implication" bullets are my inferences, not claims from the sources. Where I reconstructed a number from a messy PDF extraction, I say so.

---

## Q1. Which binding and bundling operations do VSA families use, what are their algebraic properties, and how do they encode sequences, role-filler pairs and nested structure?

### Takeaway
VSA families share addition-like bundling (superposition) and differ mainly in their binding operator. Elementwise binders (MAP, BSC, FHRR, HRR viewed in Fourier space, sparse block codes) are commutative and associative, so they can only carry abelian structure. Matrix binders (MBAT, VTB, GHRR, and the uncompressed TPR) are non-commutative, and when built from orthogonal or unitary matrices they are exactly invertible, so they can carry non-abelian groups. Exactly invertible binders do not lose information when you chain them. Approximate ones (HRR with correlation unbinding, MAP-C, VTB) do.

### Cited Findings

**Survey and comparison sources**
- Kleyko, Rachkovskij, Osipov & Rahimi wrote the reference survey in two parts. Part I covers models and data transformations (ACM Computing Surveys 55(6), Art. 130, Dec 2022, DOI 10.1145/3538531). Part II covers applications, cognitive models and challenges (ACM CSUR 55(9), Art. 175, Jan 2023, DOI 10.1145/3558000) — [Part I arXiv 2111.06077](https://arxiv.org/abs/2111.06077v2); [Part I PDF](https://redwood.berkeley.edu/wp-content/uploads/2022/11/2022_CSUR_survey_HDCVSA_part_1.pdf); [Part II arXiv 2112.15424](https://arxiv.org/abs/2112.15424v2)
- Schlegel, Neubert & Protzel compare 11 VSA implementations (Artificial Intelligence Review, 2022, DOI 10.1007/s10462-021-10110-3). They build a taxonomy of binding (quasi-orthogonal vs similarity-preserving, self-inverse vs not, exact vs approximate inverse) and run capacity experiments — [Schlegel et al. arXiv 2001.11797](https://arxiv.org/abs/2001.11797)

**Binding operators (properties as stated by Schlegel et al. unless noted)**
- **MAP** (Multiply-Add-Permute, Gayler). Binding is elementwise multiplication, which is commutative and associative. It is self-inverse. Unbinding is exact for bipolar {-1,+1} vectors (MAP-B) and approximate for continuous vectors (MAP-C). The paper notes a trade-off between exact binding (binary space) and bundling capacity (real-valued space) — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- **BSC** (Binary Spatter Codes, Kanerva). Binding is XOR. It is self-inverse, exact, commutative and associative — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- **HRR** (Plate). Binding is circular convolution, which is commutative and associative. It is not self-inverse. Unbinding uses circular correlation, which is only approximate and is neither commutative nor associative. Circular convolution approximates Smolensky's outer-product matrix by summing its wrap-around diagonals. Plate used the approximate inverse instead of the exact one because it is "more stable and robust against noise" — [Schlegel et al.](https://arxiv.org/abs/2001.11797); original: [Plate 1995, IEEE TNN](https://doi.org/10.1109/72.377968)
- **FHRR** (Fourier HRR). Binding is elementwise multiplication of unit-magnitude complex numbers, which is addition of phase angles mod 2*pi. The inverse is exact (conjugate, i.e. phase subtraction). Binding is commutative and associative. HRR and FHRR are "basically functionally equivalent", one in the spatial domain and one in the frequency domain. If FHRR phases are quantized to {0, pi}, binding becomes self-inverse and equivalent to BSC or MAP-B — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- **VTB** (Vector-derived Transformation Binding; Gosmann & Eliasmith, Neural Computation 31(5):849-869, 2019). Binding is c = V_b · a, where V_b is block-diagonal with repeated copies of b reshaped into a sqrt(D) x sqrt(D) matrix (scaled by d^(1/4)). Unbinding multiplies by the transpose V_b^T. The inverse is approximate, and the operation is neither commutative nor associative — [Schlegel et al.](https://arxiv.org/abs/2001.11797). The authors compare VTB with circular convolution on list and stack encoding capacity. They report that VTB changes vector length less than HRR binding, which helps a neural (NEF) implementation — [Gosmann & Eliasmith 2019](https://compneuro.uwaterloo.ca/publications/gosmann2019.html); [code](https://github.com/ctn-archive/vtb)
- **MBAT** (Matrix Binding of Additive Terms; Gallant & Okaywe, Neural Computation 25, 2013). Binding multiplies by a D x D orthonormal matrix, and unbinding uses the transpose, so the inverse is exact. The method is "similar to the Smolensky tensor product". In Schlegel's implementation, which derives the role matrix from a role vector by shifting, binding is neither commutative nor associative — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- **Sparse binary codes.** BSDC-SEG (sparse block codes) binds by segment-wise circular shift, which adds segment indices. It is exact, commutative and associative, and "corresponds to an angular representation as in FHRR with m elements quantized to n levels". BSDC-CDT (Rachkovskij) binds by OR plus context-dependent thinning. That is a similarity-preserving, non-quasi-orthogonal binding — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- **Cost per binding.** Elementwise binding (MAP, BSC, FHRR) is O(D). Circular convolution is O(D log D). Matrix binding (MBAT, VTB) is O(D^2). Sparse shifting is O(D) — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- **GHRR** (Generalized HRR; Yeung, Zou, Jeong, Huang, Bastian & Imani). arXiv 2405.09689 (2024, revised May 2026); listed DOI 10.1109/TAI.2026.3678232.
  - A hypervector is D unitary m x m matrices, H = [A^(1)...A^(D)] in C^(D x m x m). Binding is elementwise matrix multiplication [A^(j) B^(j)], which is non-commutative in general. Bundling is elementwise addition.
  - With m=1 it is FHRR. FHRR binding is a diagonal projection of the tensor product, and GHRR is a block-diagonal projection, so m interpolates between FHRR and a full TPR.
  - How commutative it is depends on the "diagonality" of the unitary factor Q (diagonality 1 gives FHRR-like behavior, 0 gives permutation-like behavior).
  - Binding costs O(Dm^3), against O(Dm^2) for FHRR at equal total dimension Dm^2 — [GHRR, arXiv HTML](https://arxiv.org/html/2405.09689)

**Self-inverse vs non-self-inverse**
- Kanerva's "What is the Dollar of Mexico?" analogy builds a mapping vector from two role-filler records. It works directly only with self-inverse binding. FHRR cannot solve it that way and would need iterative methods such as Plate's readout machine — [Schlegel et al.](https://arxiv.org/abs/2001.11797)

**How structures are encoded**
- **Role-filler records.** A record is a bundle of bound pairs, e.g. R_USA = Name*USA + Curr*Dollar + Cap*WDC. You query it by unbinding a role and then cleaning up the result — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- **Sequences.** One method permutes letter vectors by position (rho^k(x), a cyclic shift) and binds them into n-grams, which are then bundled. Another binds each element to a static position vector P_k before bundling — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- **Nested and hierarchical structures.** These use chunking or iterative traversal (Plate's readout machine), which costs extra computation steps — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- **TPR** (Smolensky 1990). The filler/role decomposition uses the tensor (outer) product for binding and addition for superposition. Dimensionality is the product of the filler and role dimensions — [Smolensky 1990, Artificial Intelligence 46](https://doi.org/10.1016/0004-3702(90)90007-M)

### Inferences
- **Which groups each binder can carry.** FHRR binding is exactly the group U(1)^D under componentwise multiplication. Any abelian group with a faithful representation by characters (shifts, cyclic groups Z_n, tori, and products of these) therefore maps into FHRR homomorphically and exactly. Non-abelian groups (SO(3) rotations, permutations of objects S_n, non-commuting operators in general) need matrix-valued binding: MBAT with orthogonal matrices, GHRR with unitary blocks, or a full TPR with matrix operators.
- **Associativity.** In GHRR, "operators as matrices, composed by matrix product" is associative, because matrix multiplication is. The non-associativity Schlegel reports for VTB and MBAT comes from building the matrix out of a vector and then binding vectors. It is not intrinsic to matrix binding.
- **Stage-A implication (binder choice).** The stage-A requirements are a non-commutative Op plus the ability to represent rotations, permutations and shifts. Those point to a GHRR/MBAT-style latent in which operations are unitary (or norm-bounded) matrices per block. Neither polynomial composition nor plain FHRR meets them.
- **Stage-A implication (identity element).** Every VSA binder has an identity element (the all-ones vector or the identity matrix) and, for exact binders, inverses. The DCHA latent lacks both (see Q5).

### Gaps
- I did not read Plate's 2003 book or Kanerva's 1994/2009 primary texts directly. The HRR, FHRR and BSC properties above come from Schlegel et al.'s systematization, which cites those texts.
- Graph encodings (edges as bound pairs, bundled) are covered in Kleyko et al. Part I. I did not extract specifics in this pass.
- GHRR's paper does not state an explicit unbinding formula. Using the conjugate transpose for unitary blocks follows mathematically but is my inference.

---

## Q2. How do capacity, noise and crosstalk accumulate with multi-step binding, and what is the role of cleanup memory and its link to Hopfield networks, including modern Hopfield networks?

### Takeaway
There are two distinct noise sources. (a) Approximate binding and unbinding (HRR correlation, MAP-C, VTB): its error compounds with each step of depth. (b) Superposition crosstalk: it grows with the number of bundled items k relative to dimension D. With exactly invertible unitary binding, (a) disappears, so a chain of 3, 4 or 100 bindings is exact up to floating-point error, and only bundling costs capacity. Cleanup memory (nearest-neighbor or autoassociative lookup against a codebook) removes accumulated noise. Modern Hopfield networks show that this cleanup is mathematically the transformer attention update, with exponential storage capacity.

### Cited Findings

**Bundling capacity**
- Setup: 99% retrieval accuracy for k bundled random items, with a codebook of N=1,000 items and D swept from 4 to 1156. The required D grows roughly linearly in k. FHRR (complex phases) and sparse binary VSAs are the most dimension-efficient, real-valued VSAs are intermediate, and dense binary VSAs need the most dimensions — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- "If real numbers are treated as if they were angles of a complex number, then this increases the efficiency of bundling" — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- Minimum D for 99% retrieval of 15 bundled items vs. 15 bundled role-filler pairs:

  | VSA | 15 items | 15 pairs | Increase |
  |---|---|---|---|
  | FHRR | ~330 | ~340 | +3% |
  | HRR | ~510 | ~520 | +2% |
  | VTB | ~510 | ~550 | +7% |
  | MBAT | ~510 | ~570 | +11% |
  | MAP-C | ~640 | ~620 | -3% |
  | BSC | ~750 | ~750 | 0% |
  | MAP-B | ~790 | ~780 | -1% |
  | Sparse binary (BSDC-SEG / BSDC-S) | — | — | +22% / +44% |

  The PDF text extraction of Table 2 was offset by one row, and I reconstructed it. The reading is consistent because HRR, VTB and MBAT share a Gaussian bundling operator and all show 510 for items. Check the original table before quoting exact numbers. Schlegel et al. conclude that "matrix binding (e.g. MBAT and VTB) does not significantly improve the binding and unbinding" — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- At fixed k, the codebook size N can grow exponentially in D while keeping retrieval accuracy. This is Plate's result, which Schlegel et al. confirm qualitatively for all VSAs (their Fig. 5) — [Schlegel et al.](https://arxiv.org/abs/2001.11797)

**Multi-step binding**
- Setup: bind a vector v sequentially with n random vectors, then unbind in reverse (n up to 40, D=1024). For the three approximately invertible VSAs, similarity to v decays with n. VTB is best, HRR next, MAP-C slightly worse. "All exact-invertible bindings would produce 100% accuracy". Long chains of approximate unbinding need a clean-up memory (nearest-neighbor search over atomic vectors) — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- GHRR bound-hypervector capacity (Dm^2 = 900): with 4 bound components, FHRR (m=1) decodes 83±20 items and GHRR m=4 decodes 299±61. With 1 component they are equal (about 272-279). The authors attribute FHRR's drop to its inability to distinguish permutations of bound hypervectors, which follows from commutativity — [GHRR](https://arxiv.org/html/2405.09689)
- GHRR nested trees (Dm^2 = 600): larger m keeps decoding accuracy high for deeper trees, but accuracy falls faster beyond a threshold. Values are given only in plots — [GHRR](https://arxiv.org/html/2405.09689)

**Theory and learning stability**
- Clarkson, Ubaru & Yang (2023) give rigorous dimension bounds for MAP-I, MAP-B and two sparse binary VSAs on set-membership and intersection-size tasks. They connect VSAs to sketching and Bloom filters and analyze a Hopfield-network variant for the same tasks — [arXiv 2301.10352](https://arxiv.org/abs/2301.10352)
- HRRs are numerically unstable in differentiable (gradient-trained) settings. A projection step "forces the vectors to exist in a well behaved point in space" and improved concept retrieval by over 100x (Ganesan et al., NeurIPS 2021) — [arXiv 2109.02157](https://arxiv.org/abs/2109.02157)

**Cleanup memory, Hopfield networks and attention**
- Modern Hopfield networks with continuous states store exponentially many patterns, with capacity exponential in the dimension of the associative space. They retrieve a pattern in one update with exponentially small error. Their fixed points are of three kinds: a global average, metastable averages over subsets, and single patterns. "The new update rule is equivalent to the attention mechanism used in transformers" (Ramsauer et al., 2020) — [arXiv 2008.02217](https://arxiv.org/abs/2008.02217)
- Transformer attention approximates Kanerva's Sparse Distributed Memory (Bricken & Pehlevan, NeurIPS 2021) — [arXiv 2111.05498](https://arxiv.org/abs/2111.05498)
- In the hippocampal RNS model (Kymn et al. 2024), each module is a phasor attractor. Its dynamics also denoise the input, so the modules act as cleanup. Only n = sum m_i patterns are stored, yet M = prod m_i positions are coded — [Kymn et al., arXiv 2406.18808](https://arxiv.org/html/2406.18808v1)
- Threshold Phasor Associative Memory (TPAM; Frady & Sommer, PNAS 116(36), 2019) is a fixed-point attractor network in complex state space. It is a cleanup memory for phasor (FHRR-type) patterns. It reaches high capacity with sparse phasor patterns and has a derived energy function — [arXiv 1901.07718](https://www.arxiv.org/abs/1901.07718)

### Inferences
- **Stage-A implication (noise budget).** The goal of zero-shot multi-step composition without intermediate decoding is met natively by unitary binding (FHRR, GHRR-unitary, orthogonal MBAT). The noise budget is set by superposition, not by depth. Design rule: bind freely, bundle sparingly, and insert cleanup (a Hopfield or attention lookup against a codebook of primitives) only where bundled structures are unbound.
- **Stage-A implication (norm constraint).** Ganesan et al.'s projection to a unit-magnitude spectrum plays the same role as the DCHA's constraint sum|z_k| <= 1-eps: both keep the latent in a well-behaved region. But the VSA constraint preserves norm (an isometry), which is what allows inverses and keeps errors from shrinking or blowing up. The DCHA constraint enforces contraction, which rules out inverses.
- **Stage-A implication (memory).** Cleanup memory, autoassociative memory, modern Hopfield networks, attention and SDM form one family. This gives a natural bridge to gap (3), memory management. A cleanup layer is a long-term memory of primitives, and a bundle is a short-term or working-memory superposition.
- **Where errors come from.** The capacity data suggest that, for dense VSAs, adding one level of binding costs few extra dimensions (+2% to +11% from items to pairs). Depth-related degradation comes mainly from approximate unbinding and from nested bundling, not from binding as such.

### Gaps
- I did not fetch the analytic signal-to-noise formulas versus depth: Plate's book, and Frady, Kleyko & Sommer 2018 ("A theory of sequence indexing and working memory in recurrent neural networks", cited in Schlegel et al.). The figures above are empirical.
- I did not fetch the exact GHRR nested-depth curves (plots only).

---

## Q3. How do resonator networks factorize bound representations, how are VSAs learned end-to-end with neural encoders, and what do TPR, TP-Transformer and newer 2023-2026 work add?

### Takeaway
Resonator networks solve the inverse problem: given a bound product of several factors, recover each factor. They search "in superposition" and decisively beat alternating least squares and gradient methods. The learning recipe that works in practice keeps the algebra fixed or structurally constrained (random codebooks, unitary projection) and trains only the neural encoder into it (NVSA 2023; learnable FHRR world models 2026). TPRs are the uncompressed parent of VSAs. TPR-based transformers (TP-Transformer 2019, AID 2024, DTM 2023, TPR-Attention 2026) show that TPR inductive biases help mathematical problem solving and systematic generalization.

### Cited Findings

**Resonator networks**
- Frady, Kent, Olshausen & Sommer (Neural Computation, 2020): resonator networks are recurrent networks that "interleave VSA multiplication operations and pattern completion" to factor products of code vectors. Demonstrations include parsing tree-like data structures and visual scenes — [arXiv 2007.03748](https://arxiv.org/abs/2007.03748)
- Kent, Frady, Sommer & Olshausen: resonator networks are "dramatically more effective at finding factorizations than all alternative approaches considered" (alternating least squares and several gradient-based methods). Convergence is not guaranteed, but "within a particular regime they almost always do". The advantage is attributed to nonlinear dynamics plus "searching in superposition", which balances exploration and exploitation — [arXiv 1906.11684](https://arxiv.org/abs/1906.11684)
- In the RNS grid-cell setting, the number of patterns a resonator can factor scales roughly as D^alpha, with alpha of about 2.05, 1.45 and 1.23 for 2, 3 and 4 moduli — [Kymn et al. 2024](https://arxiv.org/html/2406.18808v1)

**End-to-end learning with neural encoders**
- NVSA (Hersche, Zeqiri, Benini, Sebastian & Rahimi; Nature Machine Intelligence 5(4):363-375, 2023, DOI 10.1038/s42256-023-00630-8) — [arXiv 2203.04571](https://arxiv.org/abs/2203.04571v2); [IBM code](https://github.com/IBM/neuro-vector-symbolic-architectures)
  - Frontend. Fixed random bipolar codebooks (d=512) for 5 types, 6 sizes, 10 colors and 22 positions. A frozen dictionary of 6,600 object vectors is built by multiplicatively binding one vector from each codebook. A ResNet-18 with a 512-dimensional tanh output is trained so that its query vector matches the bundled vector of the panel's objects. Only the CNN weights are learned — [arXiv HTML v2](https://arxiv.org/html/2203.04571v2)
  - Backend. Attribute probability distributions are converted to sparse block codes (d=1024) as weighted superpositions of codewords. Continuous attributes use fractional power encoding. Binding is block-wise circular convolution. Rules are executed by binding and unbinding, followed by associative-memory cleanup — [arXiv HTML v2](https://arxiv.org/html/2203.04571v2)
  - Results. 87.7% on RAVEN, 88.1% on I-RAVEN and 68.3% on PGM. The backend is 244x faster than unrestricted PrAE (63.2 vs 15,408.5 minutes) at 96.89% vs 97.50% accuracy, and uses under 10 GB vs over 53 GB of memory. The authors claim bundling "avoids the superposition catastrophe by design" — [arXiv HTML v2](https://arxiv.org/html/2203.04571v2)
  - Stated limitations. The multiplicative encoding does not generalize to unseen attribute combinations (a multiplicative-additive variant reaches up to 72%). The dictionary search cost is suggested to be reducible with resonator networks — [arXiv HTML v2](https://arxiv.org/html/2203.04571v2)
- Learnable FHRR world models (Chung, Yeung, Lillemark, Zou, Liu & Imani; arXiv Feb 2026; NeurIPS 2025 workshop on Symmetry and Geometry in Neural Representations) — [arXiv 2602.21467](https://arxiv.org/abs/2602.21467)
  - Learnable FHRR encoders map states and actions into a complex high-dimensional space "with learned group structure". Transitions are modeled as elementwise complex multiplication.
  - Training the representations to be approximately invariant enables "strong multi-step composition directly in latent space".
  - Results: 87.5% zero-shot accuracy on unseen state-action pairs, "53.6% higher accuracy on 20-timestep horizon rollouts" (whether relative or absolute is unspecified), and 4x the noise robustness of an MLP baseline. Only one grid world was tested.
- GHRR used as attention. Replacing transformer attention with a GHRR-equivalent gave perplexity 27.54±0.08 vs 29.16±0.13 on WikiText-2 and 91.51±0.08 vs 94.78±0.23 on PTB — [GHRR](https://arxiv.org/html/2405.09689)

**Tensor Product Representations**
- Smolensky (1990): binding by the tensor product of filler and role vectors, with superposition by summation — [Artificial Intelligence 46](https://doi.org/10.1016/0004-3702(90)90007-M)
- HRR circular convolution compresses the TPR outer product by summing wrap-around diagonals — [Schlegel et al.](https://arxiv.org/abs/2001.11797). Elementwise multiplicative binding is "a lossy compression of the full tensor product" — [Kymn et al.](https://arxiv.org/html/2406.18808v1)
- TP-Transformer (Schlag, Smolensky, Fernandez, Jojic, Schmidhuber & Gao, 2019). It introduces "TP-Attention", which "explicitly encodes the relations between each Transformer cell and the other cells", going "beyond linear combination of retrieved values". It set a new state of the art on the Mathematics Dataset (56 categories of free-form math word problems) — [arXiv 1910.06611](https://arxiv.org/abs/1910.06611); [Microsoft project page](https://www.microsoft.com/en-us/research/project/tp-transformer/)
- RNNs trained on sequence tasks implicitly learn representations approximable by TPRs (tensor product decomposition networks; McCoy et al., ICLR 2019) — [arXiv 1812.08718](https://arxiv.org/abs/1812.08718)
- Differentiable Tree Machine (Soulos et al., ICML 2023): differentiable tree operations over TPR-embedded trees promote compositional generalization — [arXiv 2306.00751](https://ar5iv.labs.arxiv.org/html/2306.00751)
- AID (Attention-based Iterative Decomposition; ICLR 2024) addresses the "decomposition problem" of TPR networks (inferring roles and fillers from input). It significantly improved prior TPR models on systematic-generalization tasks — [arXiv 2406.01012](https://www.arxiv.org/abs/2406.01012)
- Soulos et al. (NeurIPS 2024): sparse tree operations, where a Transformer orders operations over vector-embedded trees, help compositional generalization under distribution shift. The approach is TPR-inspired, not a pure TPR — [arXiv 2412.14076](https://www.arxiv.org/abs/2412.14076)
- TPR-Attention (Civelekoglu & Premont-Schwarz, ICLR 2026): attention operating over TPRs. It reportedly beats existing components on combinatorial generalization — [ICLR 2026 page](https://iclr.cc/virtual/2026/10012754)

**Binding inside LLMs**
- LMs bind entities to attributes through "binding ID" vectors attached by simple addition in activation space. The IDs form a continuous subspace, linear combinations of IDs remain valid IDs, and they transfer across tasks (Feng & Steinhardt, ICLR 2024) — [arXiv 2310.17191](https://arxiv.org/abs/2310.17191)
- "Attention as Binding" (Dhayalkar, Dec 2025) is a conceptual paper with no experiments. It maps queries and keys to role spaces, values to fillers, attention weights to soft unbinding, and residual streams to superposition. It proposes explicit binding heads and hyperdimensional memory layers — [arXiv 2512.14709](https://arxiv.org/abs/2512.14709)

### Inferences
- **Stage-A implication (closest precedent).** Chung et al. 2026 is the closest published analog of a homomorphic autoencoder with zero-shot multi-step composition. It learns an encoder into FHRR so that actions act by binding, and it reports better 20-step rollouts than an MLP. Its limitation for stage A is that FHRR is abelian. Replacing the FHRR phases with GHRR unitary blocks is the obvious way to add non-commutativity. This is my proposal; I found no published version of it.
- **Stage-A implication (training recipe).** NVSA's recipe is to fix the algebra, learn the encoder, and train with a similarity loss against algebraically composed targets. For stage A this suggests training the encoder so that enc(Op(x1,x2)) ≈ enc(x1) * enc(x2) under a fixed unitary binder. Do not also learn the composition rule itself. That is a homomorphism loss with a non-learned codomain algebra.
- **Stage-A implication (parsing compositions).** Resonator networks supply the operation that DCHA lacks: given a composed latent, recover which primitive operations produced it. In stage A this could serve as a "parser" or explanation module, and its capacity is polynomial in D.
- **Math-learning link.** TP-Transformer's math-dataset result and the AID, DTM and TPR-Attention systematic-generalization results suggest that explicit role/filler structure helps compositional math. That is relevant to the project's math-learning phase. These are task-level results, not evidence about brain mechanisms.
- **Naming hazard.** "Tensor product attention" in recent LLM-efficiency literature refers to factorized KV caches, not Smolensky TPRs. I did not verify this in this pass; it is flagged only to avoid conflating the two.

### Gaps
- I could not verify TP-Transformer's exact mechanism or accuracy margins (my recollection is an elementwise product of each head's value with a learned role vector); the abstract does not state them.
- Not verified in this pass, so no claims made: neuromorphic resonator networks (Renner et al., Nature MI 2024), in-memory hardware factorizers (Langenegger et al., Nature Nanotechnology 2023), and NVSA follow-ups (Learn-VRF, ARLC).
- I did not get the exact quantitative capacity scaling of resonator networks from the Kent et al. abstract (the full paper was not read).

---

## Q4. What links VSAs and TPRs to brain models and memory: the Semantic Pointer Architecture and Spaun, Kanerva's hyperdimensional computing, and evidence that these map to neural mechanisms?

### Takeaway
There are working spiking-neuron implementations (Spaun, 2012) and normative models in which binding explains hippocampal-entorhinal coding (Kymn et al. 2024, using phasor binding; TEM 2020, using outer-product or TPR-style conjunction). Phasor VSAs map onto spike timing relative to oscillations (TPAM 2019). These are existence proofs and normative accounts. I found no direct physiological evidence that cortex computes circular convolution or any specific VSA binding.

### Cited Findings

**Spaun and the Semantic Pointer Architecture**
- Spaun (Eliasmith et al., Science 2012) has about 2.5 million spiking LIF neurons. It uses "semantic pointers", compressed neural vector representations. It takes visual image sequences as input, draws its answers with a simulated arm, and performs 8 tasks. A 2014 abstract gives 2.4M neurons, which conflicts with the usual 2.5M — [Eliasmith et al. 2012 PDF](https://compneuro.uwaterloo.ca/files/publications/eliasmith.2012.pdf); [BioSpaun arXiv 1602.05220](https://arxiv.org/pdf/1602.05220); [PMC4124604](https://pmc.ncbi.nlm.nih.gov/articles/PMC4124604)
- VTB was designed with implementation in the Neural Engineering Framework (NEF) in mind. It perturbs vector length less than circular convolution, which benefits spiking implementations — [Gosmann & Eliasmith 2019](https://compneuro.uwaterloo.ca/publications/gosmann2019.html)

**Kanerva's hyperdimensional computing and cognitive architectures**
- Kanerva (2009) introduced hyperdimensional computing as computing with distributed representations in high-dimensional random vectors — [Cognitive Computation 1:139-159](https://doi.org/10.1007/s12559-009-9009-8)
- Part II of the Kleyko et al. survey reviews the role of HDC/VSA in cognitive computing and cognitive architectures — [arXiv 2112.15424](https://arxiv.org/abs/2112.15424v2)

**Hippocampal-entorhinal models**
- Kymn et al. (NeurIPS 2024), "Binding in hippocampal-entorhinal circuits enables compositionality in cognitive maps" — [NeurIPS abstract](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4526cfacdbca6b6e184568dac91bf070-Abstract.html); [arXiv HTML](https://arxiv.org/html/2406.18808v1)
  - Position is stored as residues in a residue number system (co-prime moduli). Each residue is a phasor vector g_i(a_i) = (g_i)^(a_i), and the residues are bound by elementwise multiplication. Because g(x)⊙g(y) = g(x+y), binding implements addition.
  - The coding range M = prod m_i is exponential in the number of modules.
  - Residue memory networks "correspond to grid modules in MEC". The bound vector p(x) "can be linked to place cells in hippocampus".
  - Binding is "hypothesized to be implemented by nonlinear interactions between dendritic inputs in HC and MEC neurons".
  - Path integration works by binding velocity into the module states. Intrinsic noise gets corrected, while velocity noise causes drift that sensory cues must correct. The same binding attaches context to spatial codes.
- The Tolman-Eichenbaum Machine (Whittington et al., Cell 2020): MEC cells provide a structural basis (g), and hippocampal cells (p) are a conjunction of g with sensory input x from LEC. TEM learns grid, band, border and object-vector cells plus place and landmark cells. It predicts that remapping is not random, and the authors check this prediction against simultaneously recorded place and grid cells — [PMC7707106](https://pmc.ncbi.nlm.nih.gov/articles/PMC7707106). A secondary walkthrough states that p is the flattened outer product g x^T, i.e. a TPR-style binding — [blog, secondary](https://embodiedlanguage.substack.com/p/the-tolman-eichenbaum-machine?r=z5bsm)

**Spike-timing implementation of phasors**
- TPAM (Frady & Sommer, PNAS 2019) maps complex phasor states to precisely timed spikes. Fixed points are stable periodic spike patterns, and silent neurons (sparse patterns) let it approach the capacity of classic sparse attractor networks — [arXiv 1901.07718](https://www.arxiv.org/abs/1901.07718); [Berkeley PDF](https://redwood.berkeley.edu/wp-content/uploads/2020/08/frady-sommer-tpam.pdf)

**Memory: cleanup, Hopfield, attention and SDM**
- The modern Hopfield update is equivalent to attention — [Ramsauer et al.](https://arxiv.org/abs/2008.02217). Attention approximates Kanerva's SDM — [Bricken & Pehlevan](https://arxiv.org/abs/2111.05498)

### Inferences
- **Abelian bias of brain models.** The strongest brain-grounded VSA account is phasor (FHRR-type) binding in the hippocampal-entorhinal system. Mathematically, an RNS of grid modules is the abelian group Z_m1 x ... x Z_mK, and path integration is a group action implemented by binding. These brain models therefore support abelian group structure (translations). I found no comparably developed brain model of non-abelian binding, such as 3-D rotation composition.
- **Stage-A implication (brain alignment).** If stage A must "operate like a brain", a phasor-based binding latent connects directly to grid-cell and RNS models, to spike-timing implementations (TPAM), and to neuromorphic hardware. Non-commutative extensions (GHRR blocks) are engineering extrapolations without direct neural evidence.
- **Stage-A implication (gaps 1 and 3).** TEM and Kymn et al. are, in effect, models of memory plus binding: structural code ⊗ sensory code, stored in a Hebbian or attractor memory. That fits the project's gap (3). The resonator or attractor factorization loop also looks like iterative process control, a weak link to gap (1). This is speculative.

### Gaps
- I did not fetch Eliasmith's "How to Build a Brain" (OUP 2013) or the SPA neuron-count scaling for circular convolution (Stewart, Bekolay & Eliasmith 2011), so I make no specific claims from them.
- I found no direct neurophysiological evidence of circular-convolution or VTB binding in cortex. Claims of neural plausibility rest on existence proofs (NEF/Spaun) and normative fits (TEM, Kymn).
- Spaun 2.0 (larger model) figures are not verified.

---

## Q5. How does the Chebyshev-composition latent compare concretely, on expressiveness, invertibility, stability over 3-4+ steps, compute cost, and representing functions, sets, sequences, graphs and transformations?

### Takeaway
The DCHA composition latent is, algebraically, a contractive semigroup without an identity. Its basis atoms commute (T_m∘T_n = T_mn). It is right-linear but not left-linear, so it cannot act on superpositions, and truncation breaks associativity. In VSA terms it is a VTB-like matrix binding whose matrix is a truncated composition (Carleman/Koopman) operator. VSA/TPR algebras, specifically unitary matrix binding (GHRR or MBAT-style), are a better fit for the stated requirements: non-commutative, exactly invertible, exactly associative, stable over any depth, and acting on superpositions. Chebyshev coefficients remain a good complement for representing smooth 1-D functions as fillers, and for composing nonlinear scalar maps, which VSA binding cannot do.

### Cited Findings

**Chebyshev facts**
- T_m(T_n(x)) = T_mn(x), so the family {T_n} is "a commutative semigroup under composition". A theorem citing Ritt (1922) says that monic polynomial families commuting under composition are, up to change of variables, either the powers x^n or scaled Chebyshev polynomials. T_n(cos theta) = cos(n theta) — [Wikipedia: Chebyshev polynomials](https://en.wikipedia.org/wiki/Chebyshev_polynomials)

**Phasor binding and functions**
- FHRR binding is addition of phase angles mod 2*pi — [Schlegel et al.](https://arxiv.org/abs/2001.11797). With phasor or fractional-power encoding, g(x)⊙g(y) = g(x+y), so binding is a homomorphism from addition to elementwise multiplication — [Kymn et al.](https://arxiv.org/html/2406.18808v1)
- Vector Function Architectures (Frady, Kleyko, Kymn, Olshausen & Sommer, 2021) extend VSAs to function spaces. Inner products are similarity kernels, and vectors can represent elements of a reproducing kernel Hilbert space. Fractional power encoding (FPE) satisfies the required kernel properties, and "the distribution from which elements of the base vector are sampled determines the shape of the FPE kernel". VSA algebraic operations correspond to well-defined operations in function space — [arXiv 2109.03429](https://arxiv.org/abs/2109.03429)

**Matrix binding**
- GHRR binding is elementwise unitary-matrix multiplication. It interpolates between FHRR (m=1) and a full TPR and costs O(Dm^3) — [GHRR](https://arxiv.org/html/2405.09689)
- Matrix binding (MBAT, VTB) costs O(D^2), elementwise binding O(D), circular convolution O(D log D) — [Schlegel et al.](https://arxiv.org/abs/2001.11797)
- Learned FHRR encoders with group-structured transitions give multi-step latent composition (87.5% zero-shot accuracy, better 20-step rollouts) — [Chung et al. 2026](https://arxiv.org/abs/2602.21467)

### Inferences

All bullets below are my analysis. I believe the mathematical statements are standard, but they are not taken from the sources above unless cited.

**Algebraic diagnosis of the DCHA latent (sharpening the earlier finding)**
1. **No identity element.** The identity map is p(x) = x = T_1(x), with sum|z_k| = 1 > 1-eps. It is excluded by the constraint, so the representable set is a semigroup without a unit (not even a monoid).
2. **No inverses at all.** The only polynomials invertible under composition are affine, a·x + b with a ≠ 0, which form the non-abelian affine group Aff(1). The constraint |a| + |b| <= 1-eps forbids the inverse (slope 1/a with |1/a| > 1). So the latent contains no nontrivial group element. This is a structural reason that rotations, permutations and shifts fail, not a training issue.
3. **Commutative atoms.** The basis atoms commute (T_m∘T_n = T_n∘T_m = T_mn). Non-commutativity arises only from mixtures of basis elements. That is a weak, uncontrolled source of non-commutativity compared with GHRR, where it is tunable via "diagonality".
4. **Angle-coordinate view.** With x = cos(theta), T_n acts as theta → n·theta. That is an endomorphism of the circle group (multiplication of angle by n), not an automorphism. FHRR binding adds angles (translation, invertible). Chebyshev composition multiplies angles (scaling by integers, non-invertible for n >= 2). The two latents are therefore the additive and multiplicative halves of the same circle-group picture. In an FPE or phasor latent both are available: binding gives translations, and an elementwise integer power (e^(i·phi))^n = e^(i·n·phi) gives the Chebyshev-like scaling. Their combination realizes integer-scale affine maps on the encoded value.
5. **Composition as a matrix, and where associativity breaks.** Right-composition C_q: p → p∘q is linear in p. Truncated to degree N it is an (N+1) x (N+1) matrix (Carleman/Koopman-type). So z1∘z2 = C(z2)·z1. This is exactly the shape of VTB binding (a*b = V_b·a), with a fixed analytic, non-orthogonal V_b. Untruncated, C_(q1∘q2) = C_q2 · C_q1 (an anti-homomorphism, exactly associative). After truncation P_N, P_N·C_q2·P_N·C_q1 ≠ P_N·C_q2·C_q1, because the dropped high-degree terms of p∘q1 would have fed low-degree terms after composing with q2. This is precisely why truncation breaks associativity.
6. **Error amplification over depth.** By Markov's inequality, |p'| <= N^2 · max|p|, which is at most 64(1-eps) for N=8. A truncation error delta made at an inner step can be multiplied by up to about 64 at each later outer step. In the worst case error grows exponentially with depth. (T_n are also chaotic maps on [-1,1].) This is a worst-case bound; typical behavior was not measured. Unitary binders have amplification factor exactly 1.
7. **No superposition computing.** Composition is linear in the outer argument but not the inner: q∘(p1 + p2) ≠ q∘p1 + q∘p2 unless q is affine. You therefore cannot apply an operation to a bundle of objects in one step. VSA binding is bilinear, a*(b + c) = a*b + a*c, and this is what makes bundled records, holistic queries and resonator "search in superposition" work.

**Comparison table**

| Property | DCHA Chebyshev composition | FHRR / FPE phasors | GHRR / MBAT (unitary matrix blocks) | TPR (Smolensky) |
|---|---|---|---|---|
| Composition op | p1∘p2, truncated to degree 8 | elementwise phase addition | blockwise matrix product | outer product (operators as matrices) |
| Commutative | atoms commute; mixtures generally not | yes | no (tunable) | no |
| Associative | broken by truncation | exactly | exactly (matrix product) | exactly |
| Identity element | excluded by the norm constraint | all-ones vector | identity blocks | identity operator |
| Inverses | none | exact (conjugate) | exact (conjugate transpose) | exact if roles are linearly independent |
| Groups representable | none nontrivial | abelian (shifts, Z_n, tori) | non-abelian (rotations, permutations) via unitary representations | any linear representation |
| Non-invertible / contractive ops | yes (its native domain) | no (needs cleanup or nonlinearity) | yes, if blocks are only norm-bounded | yes (general matrices) |
| Error over 3-4+ steps | truncation error, worst case up to about 64x amplification per step | none from binding; superposition crosstalk only | none from binding (floating point only) | none (exact) but dimension grows |
| Acts on superpositions | no (not left-linear) | yes (bilinear) | yes (bilinear) | yes |
| Cost per op | about O(N^2) per channel (tiny at N=8) | O(D) | O(D·m^3) | O(d_f·d_r); dimension multiplies with nesting |
| Typical size | C x 9 | D about 300-1000 for about 15 items at 99% (Schlegel) | D·m^2 | grows as n^depth |
| Brain link | none known | grid/RNS phasors, TPAM spike timing | none direct | TEM-style conjunctive coding |

**Representing different mathematical objects**

| Object | DCHA (Chebyshev) | VSA / TPR |
|---|---|---|
| Functions | Native strength: a smooth 1-D function on [-1,1] in 9 coefficients with spectral accuracy, a deterministic cosine basis in theta. | VFA/FPE gives randomized Fourier features in high dimension, where function shift is binding and similarity is a kernel. It is less compact for smooth 1-D functions but extends to multi-dimensional inputs and composes with other structures. |
| Sets | No set operation is compatible with composition. | Bundling (sum) with membership by similarity. Capacity is roughly linear in D. |
| Sequences | Not native. | Permutation-indexed bundling, or position-vector binding. |
| Graphs | Not native. | Bundle of bound (node, permuted node) edge pairs (Kleyko Part I). |
| Transformations | Composition of nonlinear scalar maps, a unique capability, but only within a contractive semigroup. | Groups exactly via unitary binding (shifts via FPE, rotations and permutations via GHRR/MBAT). General linear maps via matrices. Nonlinear maps need networks or cleanup. |

**Stage-A design options (speculative; to be tested)**
- **(A) Replace the latent.** Use a GHRR-style latent, z in (C^(m x m))^D. Map Op(x1,x2) to a blockwise matrix product.
  - Constrain primitives to unitary blocks for group-like operations and to spectral norm <= 1 for contractive operations. This keeps the DCHA's contraction where it is wanted without excluding groups.
  - Train the encoder with a homomorphism loss against the fixed algebra (NVSA / Chung 2026 recipe).
  - Add a modern-Hopfield cleanup over a codebook of primitive operations, and optionally a resonator to factor composed latents back into primitives.
- **(B) Hybrid.** Keep Chebyshev coefficient vectors as fillers (objects that are functions), bound to roles in a VSA or TPR record.
  - Apply Chebyshev composition only where 1-D nonlinear function composition is the operation.
  - Represent "compose with q" as its (N+1) x (N+1) Koopman matrix. It then becomes a learnable matrix binder, and you can measure or regularize how far it departs from exact associativity.
- **(C) Phasor unification.** Use an FPE/phasor latent in which binding gives translations (group) and elementwise integer powers give Chebyshev-like scalings (theta → n·theta). This recovers the DCHA's semigroup as a sub-structure while adding exact invertible shifts, and it aligns with the grid-cell and RNS brain models.
- **Verdict on the research question.** VSA/TPR algebras are a better fit as the composition backbone, and Chebyshev bases are a complement as a function-filler and scalar-nonlinearity module. They are not irrelevant: the angle-coordinate correspondence (T_n ↔ phase multiplication) shows that the two live in the same circle-group framework.

### Gaps
- I found no published head-to-head comparison of polynomial-composition latents and VSA binding latents. Every comparison above is analytical.
- The Markov-inequality amplification is a worst-case bound. Typical truncation-error growth for learned DCHA latents should be measured empirically (e.g. errors at depths 1-8 against exact composition).
- I did not verify whether any work learns non-abelian group structure end-to-end with GHRR-style encoders. Chung et al. 2026 uses abelian FHRR. Related "homomorphism autoencoder" work on learned group representations (e.g. Keurti et al., ICML 2023) was outside this scope and not verified here.
