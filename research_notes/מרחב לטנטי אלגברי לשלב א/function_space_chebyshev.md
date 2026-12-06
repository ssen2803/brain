# Function-space latents from Chebyshev coefficients: numerics, algebra, linearization, ML precedent, alternatives (for stage A)

Conventions used throughout: N = 8; a channel latent is c = (c_0..c_N), f = Σ c_k T_k on [-1,1]; P_N = truncation after T_N (the orthogonal projection in the Chebyshev-weighted L² inner product). "[E1]–[E4]" are float64/float32 numpy experiments run for these notes on 2026-12-06 (recipe in Q6 Inferences). Items marked "(ID from prior knowledge, not fetched)" name a well-known paper whose identity I am sure of, but whose text I did not read in this session; verify before quoting. "Derivation" marks my own short math, not a literature claim.

## Q1. Numerical analysis: how should Chebyshev series be composed, and with what error?

### Takeaway
Chebfun never composes through a coefficient-space recurrence. It samples h(x) = g(f(x)) at Chebyshev points with its adaptive constructor, converts the samples to coefficients, and then chops the series. For stage A's fixed N = 8, the exact projection P_N(f∘g) of the degree-64 composite needs only **37 first-kind Chebyshev points** (aliasing bound n > (deg + N)/2), not 65. The engine therefore reduces to two fixed small matrices plus a Clenshaw evaluation. It is exact up to rounding, differentiable, and accurate in float32. The truncate-at-every-recurrence-step engine should be replaced.

### Cited Findings
- **Chebfun's top-level `compose` for g(f).** It checks that range(f) ⊂ domain(g) with `tol = 1000*eps*max(vscale(f), vscale(g))` and errors otherwise ("Range of F … must be in the domain of G"). If g has breakpoints, it finds `roots(f - gDom(k))` and splits f's domain there. The core call is `h = compose(f, @(f) feval(g, f), pref)`. If a piece is unresolved and splitting is on, it rebuilds that piece with the sampling constructor `chebfun(@(x) feval(op, feval(f, x)), domk, pref)`. — [Chebfun @chebfun/compose.m](https://raw.githubusercontent.com/chebfun/chebfun/master/@chebfun/compose.m)
  - *Stage-A implication:* the engine has the same precondition, range(g) ⊂ [-1,1]. The L1 bound guarantees it, because |g(x)| ≤ Σ|g_k|. If the bound is relaxed (see Q2), an explicit range guard is needed.
- **Chebfun's tech-level `compose` (chebtech).** It does **not** combine coefficients. It wraps the operation as a function handle and calls the constructor, `f = f.make(op, data, pref)`, with `pref.minSamples = max(pref.minSamples, length(f))` (and `length(g)`), `pref.sampleTest = false` and `pref.chebfuneps = max(eps, pref.chebfuneps)`. The docstring says G(F) errors if F's range is not in [-1,1]. — [Chebfun @chebtech/compose.m](https://raw.githubusercontent.com/chebfun/chebfun/master/@chebtech/compose.m)
  - *Stage-A implication:* the reference library uses "values at Chebyshev points + transform to coefficients". The coefficient-space recurrence T_{k+1}(g) = 2g·T_k(g) − T_{k−1}(g) with per-step truncation is not the standard method.
- **Chebfun's constructor is adaptive.** It samples on Chebyshev grids of 17, 33, 65, … points, computes coefficients, and stops when `standardChop` judges the coefficients have decayed to tolerance. A `sampleTest` then checks the result at arbitrary points. — [Aurentz & Trefethen, "Chopping a Chebyshev series" (arXiv 1512.01803)](https://arxiv.org/abs/1512.01803). ChebPy, the Python port, also supports adaptive-degree composition. — [ChebPy on PyPI](https://pypi.org/project/chebfun/0.9.1/)
  - *Stage-A implication:* with a fixed N there is no adaptivity, so monitor what is lost instead. Log the tail mass Σ_{k>N}|a_k(f∘g)| from a high-resolution reference; this is a fixed-N analogue of standardChop.
- **Decay and convergence bounds (Trefethen, ATAP, extended ed. 2019, as restated in lecture notes).**
  - Analytic case: if f is analytic in the Bernstein ellipse E_ρ with |f| ≤ M, then |a_0| ≤ M and |a_k| ≤ 2Mρ^{−k}. The projection error is ‖f − f_n‖∞ ≤ 2Mρ^{−n}/(ρ−1), and the interpolant error is ‖f − p_n‖∞ ≤ 4Mρ^{−n}/(ρ−1).
  - Finite-smoothness case: if f^{(ν)} has total variation V, then |a_k| ≤ 2V/(π(k−ν)^{ν+1}) and the projection error is ≤ 2V/(πν(n−ν)^ν).
  - Sources: [cpraveen, Notes on Numerical Analysis §7.6](https://cpraveen.github.io/numa/chebintconv), [Oxford course handout (Trefethen), via search snippet](https://courses.maths.ox.ac.uk/mod/resource/view.php?id=45583)
  - *Stage-A implication:* coefficients decaying like 0.6^k correspond to ρ ≈ 1/0.6 ≈ 1.67, so ρ^{−8} ≈ 1.7%. That is the scale of the per-step truncation loss and agrees with the 0.5–1% associativity defect already measured in (c). With no decay (ρ → 1) the bounds give no protection, which agrees with the measured 25–30%.
- **Aliasing on Chebyshev grids.** On the grid cos(kπ/n), 0 ≤ k ≤ n, the polynomials T_m, T_{2n±m}, T_{4n±m}, … take identical values. The interpolant's coefficients are therefore sums of aliases, c_k = a_k + Σ_{j≥1}(a_{2jn−k} + a_{2jn+k}). On first-kind (Gauss) nodes the alias sums carry alternating signs. The sign and index conventions differ by node family. — [McMaster formula sheet](https://ms.mcmaster.ca/~bprotas/MATH3Q03d/formula_sheet_v1.pdf); [Embree, VT Math 5466 lecture 15](https://personal.math.vt.edu/embree/math5466/lecture15.pdf); [tensor-product version, arXiv 1504.04693](https://arxiv.org/pdf/1504.04693)
- **[E1] Number of nodes for an exact projection.** Setup: random degree-8 f and g with Σ|c_k| = 0.99, so f∘g has degree 64. Maximum error of the first 9 coefficients computed from n first-kind Chebyshev points, against the exact projection:
  - n = 30: 1.2e-3
  - n = 34: 2.4e-4
  - n = 36: 3.9e-5
  - **n = 37: 4.6e-16**
  - n = 38: 4.2e-16
  - n = 65: 0
  - Source: local experiment (see Q6).
  - *Stage-A implication:* exact P_N(f∘g) needs n > (D + N)/2 nodes, where D is the degree of the exact composite. For one step, D = N² = 64, so n = 37. The general rule is the Chebyshev analogue of the "3/2 dealiasing rule"; for a plain product, D = 2N and n > 1.5N.
  - For one-shot reference projections of k-step chains, D = N^k: n = 261 for 3 steps and n = 2053 for 4 steps. Both are trivially cheap, so the ground-truth latent for the zero-shot evaluation can be computed **exactly**.
- **Stability of Clenshaw's algorithm.**
  - Barrio's analysis: the forward error is O(m) near x = 0 and O(m²) near the endpoints; Forsythe's method is O(m³) near the endpoints. — [Barrio, Springer](https://link.springer.com/article/10.1023/A:1021993312929)
  - Smoktunowicz showed Clenshaw is backward stable under natural conditions. Gentleman (1969) first noted the larger rounding errors near ±1. Reinsch proposed a stabilizing modification, analysed by Oliver (1977). Hasegawa (2001) analysed derivatives. — [survey text, core.ac.uk](https://core.ac.uk/download/191357627.pdf)
  - A 2023 paper bounds the overhead of Clenshaw for Chebyshev series at d² log(d)·‖p‖_sup. — ["An Improved Classical Singular Value Transformation for Quantum Machine Learning", arXiv 2303.01492](https://arxiv.org/pdf/2303.01492)
  - *Stage-A implication:* at N = 8 the worst case is about 64·log 8 ≈ 133 ulps. [E4] measured 6.6e-8 maximum coefficient error for the whole engine in float32 (see Q6). Rounding is not the problem; truncation is.

### Inferences
- **Recommended composition engine (exact projection, dealiased pseudo-spectral).** For each channel, compute h = P_N(f∘g) as follows:
  1. Precompute the buffers. Nodes: θ_j = (j+½)π/37, x_j = cos θ_j. Synthesis matrix: S ∈ ℝ^{37×9}, S_{jk} = cos(kθ_j). Analysis matrix: A ∈ ℝ^{9×37}, A_{kj} = (2/37)cos(kθ_j), with row 0 halved.
  2. Compute G = S·g. Then |G| ≤ Σ|g_k| < 1, so Clenshaw's argument stays inside the interval and away from the endpoints by ε.
  3. Evaluate V = Clenshaw(f, G): eight elementwise steps.
  4. Compute h = A·V. This equals P_N(f∘g) exactly, up to about 1e-16 in float64 and 1e-7 in float32.
  - This is Chebfun's method (values at Chebyshev points → coefficients) with a fixed, alias-free node count instead of adaptivity.
  - Cost is about 1k flops per channel pair. Gradients are exact: the result is linear in f, and through Clenshaw it depends on g via f′(G).
- **Why per-step truncation is worse (consistent with (c)).** Each truncated product P_N(g·P_N T_k(g)) discards its tail, and the discarded error re-enters through later recurrence steps. The exact method discards once. Any engine that truncates inside the recurrence also computes a different polynomial for each bracketing.
- **Coefficient decay degrades under composition (derivation).** Via the Joukowski map, T_n(½(z+z⁻¹)) = ½(zⁿ+z⁻ⁿ), so T_n maps E_ρ onto E_{ρⁿ}.
  - Hence if f is analytic in E_{ρ_f}, then f∘T_n is in general analytic only in E_{ρ_f^{1/n}}. Composition with high-degree, high-frequency inner maps shrinks the ellipse and fattens the tail beyond N.
  - The high-frequency penalty on the **inner** latent g is what keeps g(E_ρ) small and the composite close to band-limited.
- **The high-frequency penalty is a weighted H¹ seminorm (derivation).** By Parseval with x = cos θ, Σ k² c_k² = (2/π)∫_{-1}^{1} f′(x)² √(1−x²) dx. Error propagates through composition as ‖f∘g − f∘ĝ‖ ≤ ‖f′‖∞‖g − ĝ‖. For degree-N self-maps of [-1,1], ‖f′‖∞ can reach N² = 64, attained by T_N ([Markov brothers' inequality](https://en.wikipedia.org/wiki/Markov_brothers%27_inequality), not fetched). Since ‖T_k′‖∞ = k², we also have ‖f′‖∞ ≤ Σ k²|c_k|.
  - *Stage-A implication:* consider adding Σ k²|c_k| (an L1-weighted penalty) as a direct **Lipschitz bound** on each outer map. It controls the per-step error amplification in 3- and 4-step chains. The weighted L² version Σ k² c_k² underweights the endpoints, where |f′| peaks.
- **Define the equivariance target exactly.** The target for x12 should be P_N(f1∘f2) computed by the 37-node engine. For 3- and 4-step evaluation, report three quantities: (i) E(x123) against the exact one-shot reference P_N(f1∘f2∘f3) from 261 nodes, (ii) against C(C(z1,z2),z3), and (iii) against C(z1,C(z2,z3)). The gap between (ii) and (iii) and the reference is pure **engine** error. The rest is **encoder** equivariance error. This splits the zero-shot error into a model-free part and a learned part.

### Gaps
- The ATAP text itself could not be read: the PDF was fetched but not parsed, because no PDF library is installed. Theorem numbers (decay and convergence ≈ Thms 7.1–7.2 and 8.1–8.2; aliasing ≈ Thm 4.2) are recalled from memory. The bounds are cited through lecture notes that restate ATAP.
- Not consulted: Boyd's *Chebyshev and Fourier Spectral Methods* (aliasing and the 3/2 rule), Orszag (1971), and Mason & Handscomb. The 37-node count is derived from the aliasing identity and verified numerically [E1], not quoted from a textbook.
- I found no published error bound specific to **composition** of truncated Chebyshev series as a function of the decay of both factors. The ellipse-mapping argument above is my derivation.
- The near-best constant of Chebyshev projection versus best approximation (a Lebesgue constant growing like log N) was not verified in this session.

## Q2. Algebra: what is the real structure of the latent space?

### Takeaway
Under composition, ℂ[x] (or ℝ[x]) is a monoid whose units are exactly the degree-1 polynomials. Ritt's theorems say factorizations are unique up to these units and two exceptional families, power maps and Chebyshev polynomials. Restricted to self-maps of [-1,1], the units shrink to {x, −x}.

The stage-A L1 ball Σ|c_k| ≤ 1−ε excludes the identity T_1, **every** T_k, and ±x. So the latent set is a semigroup *without identity*, it is not closed even under exact composition, and per-step truncation makes it a non-associative magma. A learned homomorphism is identifiable at most up to the ℤ₂ automorphism c_k ↦ (−1)^{k+1}c_k (f ↦ −f(−x)). Commutative data operations can only land in power-map or Chebyshev families.

### Cited Findings
- **Ritt's First Theorem.** Any two complete decompositions f = u₁∘…∘u_r into indecomposables have the same length, and their degrees agree up to a permutation. Zieve & Müller strengthen this: the corresponding factors have isomorphic monodromy groups. Any two complete decompositions are linked by a finite chain of "Ritt moves" (replacing an adjacent pair uᵢ∘uᵢ₊₁ with the same composite), but the length of that chain is not bounded by Ritt's procedure. — [Zieve & Müller, "On Ritt's polynomial decomposition theorems", arXiv 0807.3578 (2008)](https://ar5iv.labs.arxiv.org/html/0807.3578)
- **Ritt's Second Theorem.** If a∘b = c∘d with gcd(deg a, deg c) = gcd(deg b, deg d) = 1, then up to composing with linears (and possibly swapping the pairs), the quadruple is either (T_n, T_m, T_m, T_n) or (Xⁿ, Xˢh(Xⁿ), Xˢh(X)ⁿ, Xⁿ). Linears act as units: f and g are "equivalent" if f = ℓ₁∘g∘ℓ₂. The paper works over ℂ. Its canonical decomposition consists of blocks that are either indecomposables not equivalent to Xⁿ or T_n, or blocks equivalent to Xⁿ or T_n. Theorem 1.4: if a∘b = f^{⟨e⟩}, then a and b are iterates of f up to a bounded remainder. — [Zieve & Müller](https://arxiv.org/abs/0807.3578)
  - *Confirms (b):* only linears are invertible.
- **Commuting polynomials (Julia–Ritt).** A commuting pair falls into one of three cases up to affine conjugacy: both monomials, both Chebyshev polynomials (up to sign), or a mixed family sharing a common iterate.
  - "Chains" (pairwise-commuting sets with one polynomial of each degree) are, up to linear conjugacy, exactly the monic monomials and the Chebyshev polynomials (Block–Thielman; Jacobsthal, 1950s).
  - Ritt first classified polynomials with a common iterate. Dorfer & Woracek extended this to fields whose characteristic does not divide the degrees. Bertram characterized the polynomials commuting with a Chebyshev polynomial.
  - Sources: [arXiv 2412.10465v1](https://arxiv.org/html/2412.10465v1); ["Division properties of commuting polynomials", arXiv 2404.01605](https://arxiv.org/pdf/2404.01605)
- **[E2] The L1 ball is not closed under composition.** Setup: f and g on the boundary Σ|c_k| = 0.99, 300 samples. The exact P_N(f∘g) left the ball (L1 > 0.99) in 18% of samples without decay (maximum L1 = 1.61) and in 8% with 0.6^k decay (maximum 1.39). The sup-norm stayed below 1 in every sample (maximum 0.967 and 0.957). — local experiment.

### Inferences
- **Units and the L1 constraint (derivation).** The affine map ax+b sends [-1,1] into itself iff |a|+|b| ≤ 1, which is exactly the L1 condition on (c_0, c_1). It is a bijection of [-1,1] only for ±x. So the group of units of the polynomial self-maps of [-1,1] is ℤ₂ = {x, −x}.
  - With Σ|c_k| ≤ 1−ε, the identity T_1 is excluded (its L1 norm is 1), and so is every T_k (also L1 = 1). The Chebyshev chain, the most structured, exactly-commuting family in Ritt's theory, lies **outside** the latent set.
  - This deepens (b): the latent set is not a monoid, the "do nothing" operation has no exact code, and composites escape the set ([E2]).
  - *Stage-A implication:* if multi-step composition is fed back into the engine without reprojection, the inputs to later steps leave the encoder's feasible set. That is a distribution shift for any learned component, though not for the weight-free engine itself.
  - Better constraint set: the sup-norm ball {‖f‖∞ ≤ 1−ε} on [-1,1]. It is convex, contains ±x and all T_k (up to ε), and the *exact* composite of two of its members stays inside, because self-maps compose to self-maps. Only P_N can push a result slightly outside. Enforce it cheaply and differentiably with a radial rescale, c ← c / max(1, max_j|f(x_j)|/(1−ε)), on a dense Chebyshev grid of about 4N–8N points with a small safety margin. The grid-to-sup factor is a gap.
- **Idempotents, zeros and collapse (derivation).** From deg(e∘e) = deg(e)², the idempotents are exactly x and the constants. Constants are left zeros (c∘g = c) and form a two-sided ideal (f∘c and c∘f are both constant).
  - *Stage-A implication:* near-constant latents make the equivariance loss trivially small. An encoder that ignores x2 and outputs E(x12) ≈ E(x1) ≈ constant satisfies ‖E(x12) − C(E(x1),E(x2))‖ ≈ 0.
  - With a deliberately low-capacity decoder, reconstruction may not prevent this. Add an anti-collapse term, for example a variance floor on the non-constant coefficients c_1..c_N across the batch.
  - Note also that the stage-A LayerNorm already removes the mean of the coefficients. That removes f(1), not the constant mode c_0, so it does not prevent this collapse.
- **Cancellation (derivation).** The monoid is right-cancellative: a nonconstant g has infinite image, so f∘g = h∘g implies f = h. It is not left-cancellative: x²∘x = x²∘(−x). Degree is a monoid homomorphism to (ℕ, ×). The truncated latent destroys this grading, since every composite is forced to degree ≤ 8, so "how many operations were composed" is not recoverable from degree.
- **Truncation is not a ring homomorphism (derivation; deepens (c)).** Even truncated **multiplication** is non-associative at N = 2: P(P(T₂T₂)·T₁) = ½T₁, but P(T₂·P(T₂T₁)) = ¼T₁.
  - Root cause: span{T_k : k > N} is not an ideal, since T_{N+1}·T_N = ½(T_{2N+1} + T_1) has a T_1 component. In the monomial basis, (x^{N+1}) *is* an ideal; that is why power-series jets compose exactly (Q3).
  - So any coefficient-space Chebyshev algebra with per-step truncation is a magma. No choice of truncation order can fix this.
- **Conjugation and identifiability (derivation).** If σ is any automorphism of the engine C that preserves the constraint set and the penalties, then E′ = σ∘E with D′ = D∘σ⁻¹ gives identical losses.
  - The affine inner automorphisms f ↦ a∘f∘a⁻¹ preserve [-1,1] only for a = ±x. The case a = −x gives f ↦ −f(−x), i.e. c_k ↦ (−1)^{k+1}c_k. It commutes with P_N (T_k(−x) = (−1)^kT_k(x)), with the engine, with the L1 and sup bounds, and with Σk²c_k².
  - So the latent is identifiable at best **up to this ℤ₂ sign pattern**. That is benign; fix it, for example, by a sign convention on c_1.
  - Conjugation by a non-affine homeomorphism φ of [-1,1] preserves exact composition of continuous self-maps, but it does not preserve "degree ≤ N". So truncation and the polynomial ansatz are what pin down the coordinates, and identifiability is only as good as the fidelity of the truncation.
  - Without the truncation, any φ-conjugate encoder would be equally homomorphic. Example: T_n = cos∘(n·)∘arccos, so the Chebyshev family is conjugate to angle-multiplication maps.
- **Commutative data operations (derivation from Julia–Ritt).** If Op is commutative on the data (x12 = x21), a perfect encoder must map the data into a commuting family. Within [-1,1] self-maps (where only ±x conjugation is available) that means:
  - iterates of a common polynomial,
  - power maps x^n, or
  - ±T_n.
  - Within N = 8, T_m∘T_n = T_{mn} is exactly representable only for mn ≤ 8.
  - *Stage-A implication:* commutative operations in the training data collapse the usable latent space to a few discrete families. They should be represented by a different exact operation, such as pointwise addition or multiplication (exact in values-at-nodes; Q5), not by composition.

### Gaps
- I found no source classifying the automorphisms of the composition monoid restricted to polynomial self-maps of [-1,1]. The ℤ₂ claim is a derivation that assumes affine conjugations are the only relevant automorphisms.
- Ritt and Zieve–Müller work over ℂ. Real-coefficient subtleties of decompositions were not checked.
- I did not read Ritt (1922/1923) or Julia (1922) in the original. The commuting classification is cited via 2024 arXiv papers.
- The factor between the sup-norm and the maximum on an m-point grid for degree-N polynomials (Ehlich–Zeller type bounds) was not sourced.

## Q3. Linearizing composition: Carleman/Bell matrices and a Chebyshev-basis analogue

### Takeaway
Composition with g is a *linear* operator K_g: h ↦ h∘g, and K_{g∘h} = K_h K_g (an anti-homomorphism; transpose to preserve order).

- **Monomial basis with g(0) = 0:** the matrix (Bell/Jabotinsky) is triangular, so finite sections multiply exactly. Truncated power series ("jets") at a fixed point form an exact finite-dimensional **group**.
- **Chebyshev basis:** the (N+1)×(N+1) section K_g reproduces one exact projected composition, K_g f = P_N(f∘g), to machine precision. But sections multiply exactly **only for affine g** (they are upper-triangular). For non-affine maps the product of sections is off by 11–42% (median relative Frobenius error).
- A matrix-product latent gives associativity and groups by construction, at the cost of drifting off the set of genuine composition operators.

### Cited Findings
- **Jabotinsky/Bell matrices (Wikipedia).**
  - Definition: B_{n,k} is defined by f(x)^k = Σ_n B_{n,k} xⁿ. The matrix is "an infinite matrix used to convert function composition into matrix multiplication".
  - Composition rule: B(f∘g) = B(g)B(f). The transpose convention preserves order. Also B(fⁿ) = B(f)ⁿ and B(f⁻¹) = B(f)⁻¹ when the inverse exists.
  - If f(0) = 0, B(f) is lower triangular and its entries are ordinary Bell polynomials of the coefficients of f (hence "Bell matrix").
  - There is a weighted generalization B^Ω (e.g. Ω_n = 1/n!).
  - The page does not discuss orthogonal-polynomial bases.
  - Source: [Wikipedia: Carleman matrix → Jabotinsky matrix](https://en.wikipedia.org/wiki/Jabotinsky_matrix)
- **Uses of Carleman matrices.** They are used in iteration theory to build continuous (fractional) iterates. Bell matrices handle series without a constant term, and Carleman matrices extend this to series with a constant term. — [Aldrovandi, "Tetration: an iterative approach", arXiv 1410.3896](https://arxiv.org/pdf/1410.3896); ["Continuous time evolution from iterated maps and Carleman linearization", arXiv math-ph/0002044](https://arxiv.org/pdf/math-ph/0002044)
- **Truncation error of Carleman linearization (for ODEs, monomial basis).** Explicit error bounds: [Forets & Pouly, arXiv 1711.02552](https://arxiv.org/abs/1711.02552). Convergence of the truncated system as its order grows: [Amini et al., arXiv 2207.07755](https://arxiv.org/pdf/2207.07755). A 2026 result builds the monomial-basis system with an "overflow" term that is dropped on truncation: [arXiv 2606.24473](https://arxiv.org/pdf/2606.24473). The search found **no** Chebyshev-basis Carleman analysis.
- **[E3] Chebyshev-basis composition-operator matrix.** Column j of K_g is P_N(T_j∘g). Local experiment results:
  - K_g f = P_N(f∘g) holds to 5.6e-17.
  - For affine a₁ and a₂, ‖K_{a₁∘a₂} − K_{a₂}K_{a₁}‖ = 7.8e-16, and K is upper-triangular.
  - For random non-affine g and h on the L1 boundary, the relative error ‖K_hK_g − K_{P_N(g∘h)}‖_F / ‖K_{P_N(g∘h)}‖_F has median 0.42 (max 0.85) without decay and median 0.11 (max 0.45) with 0.6^k decay.

### Inferences
- **Why jets are exact and Chebyshev sections are not (derivation).** (f∘g) mod x^{N+1} depends only on f and g mod x^{N+1} when g(0) = 0, because (x^{N+1}) is an ideal and composition with g preserves it. So N-jets of maps fixing 0 form a finite-dimensional group (invertible iff g′(0) ≠ 0), and the Bell section is an exact representation.
  - In the Chebyshev basis, the span of T_{>N} is not an ideal (Q2), and K_g maps degree ≤ N into degree ≤ N·deg g. The finite section is closed only when deg g = 1, which explains [E3].
  - *Stage-A implication:* an exact group representation of *non-affine* maps in finite dimension exists only **locally** (Taylor jets at a common fixed point). Global behaviour on [-1,1] is lost, and maps with different fixed points cannot be composed.
- **The engine as a matrix (derivation, verified by [E3]).** P_N(f∘g) = K_g f exactly, where K_g = A·[T_j(S g)]_{j=0..N} is built from the same 37-node buffers as the Q1 engine. So "build K_g, then matmul" is an equivalent, equally exact implementation. It exposes the anti-homomorphism: if x12 = Op(x1, x2) means f1∘f2, then K_{f1∘f2} = K_{f2}K_{f1}. Fix the order convention in the spec.
- **Option: a matrix-valued latent channel.** Carry M = K_z, or a free learned (N+1)² matrix, alongside z, and compose by matrix product. This is associative by construction, so 3- and 4-step chains have no bracketing ambiguity, and it allows inverses and groups.
  - The cost is drift: products of sections leave the variety {K_g}, by 11–42% per step according to [E3].
  - The defect ‖K_{E(x12)} − K_{E(x2)}K_{E(x1)}‖ is a useful *diagnostic* of how far the learned latents are from the regime where composition linearizes, i.e. near-affine or strongly decaying.
- **Groups (consistent with (b)).** Within [-1,1] self-maps, only ±x have exact finite-section representations. A group action in the data (rotations, shifts) therefore has to live in a matrix part, in the style of the Homomorphism Autoencoder (Q4), or in a non-polynomial function family (Möbius/flows, Q5). It cannot live in polynomial composition.

### Gaps
- No literature was found on Chebyshev-basis Carleman matrices or on bounds for the finite-section defect ‖K_hK_g − K_{g∘h}‖ in terms of coefficient decay. The numbers are empirical only [E3].
- I did not search the Koopman/EDMD literature with Chebyshev dictionaries. That literature is the most likely place where such bounds exist.

## Q4. ML work that uses polynomial, Chebyshev or orthogonal-basis coefficients

### Takeaway
Chebyshev and orthogonal-basis coefficients are standard as **parameters** (ChebNet filters, Chebyshev-KAN edges) and as **input/output representations of functions** (Spectral Neural Operator, function encoders, Neural Spectral Methods). I found no prior work that uses Chebyshev coefficients as an *autoencoder latent* with a *weight-free coefficient-space composition engine*.

The closest analogues of the stage-A equivariance loss are the Homomorphism Autoencoder (learned matrix group representations) and Koopman autoencoders (linear latent dynamics). 2026 work on composition in learned latents (JEPA-style) reports weak strict zero-shot composition unless composition is built in.

### Cited Findings
- **Chebyshev-polynomial KAN (SS et al., May 2024).** Each edge's learnable function is a weighted sum of Chebyshev polynomials. Inputs are rescaled to [-1,1], the polynomials are computed with the three-term recurrence, and the coefficient tensor is trained. Follow-ons include a physics-informed Chebyshev KAN for fluids (2024) and AC-PKAN (2025). — [arXiv 2405.07200](https://arxiv.org/abs/2405.07200); [arXiv 2411.04516](https://arxiv.org/pdf/2411.04516); [arXiv 2505.08687](https://arxiv.org/pdf/2505.08687)
- **Function encoders (Ingebrand et al.).** A function is represented as a weighted combination of *learned* nonlinear basis functions, and the coefficients are passed as context. Papers:
  - Zero-shot RL (2024) — [arXiv 2401.17173](https://arxiv.org/abs/2401.17173)
  - Neural-ODE basis functions, with coefficients identified from a single trajectory and no gradient updates (2024) — [arXiv 2405.08954](https://arxiv.org/abs/2405.08954)
  - Hilbert-space transfer theory (2025): least-squares training and a universal approximation theorem. It distinguishes interpolation within the convex hull of training functions (type 1) from extrapolation to their linear span (type 2), and guarantees cover only tasks in the span. — [arXiv 2501.18373](https://arxiv.org/html/2501.18373v1)
- **Spectral Neural Operator (Fanaskov & Oseledets).** Domain and codomain are represented by Chebyshev or Fourier series, and the network maps finite coefficient vectors to coefficient vectors. The authors say it "never suffers from aliasing" and "may include many exact (lossless) operations on functions". They argue that integral-transform operators such as FNO carry a systematic aliasing bias, and report SNO superior to FNO and DeepONet on many operators.
  - Publication: arXiv 2022, revised 2024; *Doklady Mathematics* 108 (2023). Code: github.com/vlsf/sno.
  - Sources: [arXiv 2205.10573](https://arxiv.org/html/2205.10573v2); [code](https://github.com/vlsf/sno)
- **Neural Spectral Methods.** Self-supervised learning in the spectral domain for PDEs. Search snippet only; details not read. — [arXiv 2312.05225](https://arxiv.org/pdf/2312.05225)
- **ChebNet (Defferrard et al., NeurIPS 2016).** Graph-convolution filters as Chebyshev polynomials of the graph Laplacian; the coefficients are filter parameters. — [arXiv 1606.09375](https://arxiv.org/abs/1606.09375) (ID from prior knowledge, not fetched)
- **DeepONet, FNO and functa (Dupont et al. 2022: neural-field latents, "functa").** These are the operator-learning and neural-field baselines. — DeepONet [arXiv 1910.03193](https://arxiv.org/abs/1910.03193); FNO [arXiv 2010.08895](https://arxiv.org/abs/2010.08895); functa [arXiv 2201.12204](https://arxiv.org/abs/2201.12204) (IDs from prior knowledge, not fetched)
- **Homomorphism Autoencoder (Keurti, Pan, Besserve, Grewe, Schölkopf; ICML 2023).** The latent space carries a *learned group representation*, trained on 2-step transitions. The loss comes from the commutative diagram of an equivariant map. It needs no prior knowledge of the group, and a sparsity regularizer encourages disentangling. — [arXiv 2207.12067](https://arxiv.org/abs/2207.12067); [PMLR](https://proceedings.mlr.press/v202/keurti23a.html)
- **Koopman autoencoders (Lusch, Kutz, Brunton 2018).** Learned coordinates in which iteration of a nonlinear map becomes a linear operator. — [arXiv 1712.09707](https://arxiv.org/abs/1712.09707) (ID from prior knowledge, not fetched)
- **Composition in learned latents, 2024–2026.**
  - **Func-JEPA** (A. Moreno Arcas, arXiv, 14 Nov 2026). Pretrained on symbolic forms of functions. The latent is meant to imitate H¹: the latent norm is computed exactly from the function, and the latent direction is learned to match Sobolev angles. Differentiation is a learned latent operator, and composition is a downstream task for lightweight modules on the frozen encoder. A search snippet claims a learned square operator plus latent linearity recovers a quadratic with 44.4% accuracy; I could not confirm this on the abstract page. — [arXiv 2611.19542](https://arxiv.org/abs/2611.19542)
  - **BRo-JEPA** (search snippet only). Direct zero-shot prediction on unseen composed operations reaches about 2.65% (MLP). A compositional-consistency loss lifts this to about 94%, but the authors note that the composed operations leak into training through that loss. — [arXiv 2606.01372](https://arxiv.org/pdf/2606.01372)
  - **Neural operator splitting.** A test-time search over compositions of pretrained PDE operators in a shared latent space. — [arXiv 2602.00884](https://arxiv.org/html/2602.00884)
  - **LatentDDM**, learnable composition of a frozen local operator (NeurIPS 2026). — [listing](https://neurips.cc/virtual/2026/156519)
  - **Meta-learned Transformers** compose novel function pairs near human accuracy (2024). — [arXiv 2403.12201](https://arxiv.org/pdf/2403.12201)

### Inferences
- **What is new in stage A.** Its distinctive element is an *exact, weight-free* algebra in latent space. SNO shares the principle ("exact lossless operations on coefficients", no aliasing). HAE and Koopman AEs instead learn the operator, as matrices. Because C is fixed, all the burden falls on E landing in a region where C is faithful: strong coefficient decay and a range inside [-1,1].
- **Function-encoder guarantees do not carry over.** Their guarantees are about linear spans. Composition is bilinear in f and of degree N in g's coefficients, so span-based transfer guarantees do not apply. Multi-step zero-shot also carries a **distribution shift**: composites have different coefficient statistics than single maps, e.g. 8–18% of composites leave the L1 ball [E2].
- **Chebyshev-KAN is the same range problem.** A Chebyshev-KAN *is* a network of composed truncated Chebyshev series, evaluated pointwise rather than composed in coefficient space. It must squash inputs into [-1,1], which is the same range constraint as the engine. Its layers could serve as E or D components, and its normalization practice is the same choice stage A faces.
- **Avoid leakage in evaluation (BRo-JEPA lesson).** Keep all 3- and 4-step composites out of every training loss, including the stop-gradient equivariance target. Otherwise the "zero-shot" result is not strict.

### Gaps
- Absence of evidence: a limited search found no "Chebyshev-coefficient autoencoder with homomorphic composition" paper. A deeper search is needed: OpenReview 2025–2026, and terms such as "polynomial latent", "spectral latent", "algebraic latent".
- Not searched: operator learning for iterated or dynamical maps in Chebyshev coordinates beyond the Koopman line (EDMD with Chebyshev dictionaries, "learning iterated maps").
- The details of FNO, DeepONet, functa, ChebNet and Koopman AE were not re-read in this session.

## Q5. Alternatives that keep composition closed more exactly

### Takeaway
Exact closure under composition with a fixed-size code is available only from four directions. Each gives up something: smoothness, globality, expressivity, or being a function rather than an operator.

- **(a) Discrete or finite structure:** maps of a finite node set; piecewise-linear maps whose breakpoint count grows.
- **(b) Local jets** at a fixed point.
- **(c) Low-dimensional groups with matrix representations:** affine maps, Möbius maps of [-1,1].
- **(d) Operator/matrix latents:** Koopman, HAE, Q3.

A Chebyshev latent with the exact-projection engine is the best *global, smooth, fixed-size* option, but it is intrinsically non-associative. Its defect is controlled by coefficient decay.

### Cited Findings
- **Jets.** Bell/Jabotinsky matrices of series with f(0) = 0 are triangular and represent composition exactly, including inverses. — [Wikipedia: Jabotinsky matrix](https://en.wikipedia.org/wiki/Jabotinsky_matrix)
- **Matrix latents** (HAE, Koopman AE). See Q4. — [arXiv 2207.12067](https://arxiv.org/abs/2207.12067)
- **Monotone rational-quadratic splines (Neural Spline Flows, Durkan et al. 2019).** Invertible with an analytic inverse. Flows compose by *stacking* layers. — [arXiv 1906.04032](https://arxiv.org/abs/1906.04032) (ID from prior knowledge, not fetched)
- **Thompson's group F.** The piecewise-linear homeomorphisms of [0,1] with dyadic breakpoints and slopes that are powers of 2 form a group under composition. — [Wikipedia: Thompson groups](https://en.wikipedia.org/wiki/Thompson_groups) (not fetched)
- **SNO:** coefficient-space exact operations (Q4). — [arXiv 2205.10573](https://arxiv.org/html/2205.10573v2)

### Inferences
Comparison of options (derivations; elementary facts):

| Representation | Closed under ∘ with fixed size? | Associative? | Inverses / groups | Global on [-1,1]? | Notes for stage A |
|---|---|---|---|---|---|
| Chebyshev coeffs + per-step truncation (current spec) | yes (by truncation) | no (0.5–30% defect) | only ±x | yes | replace the engine with exact projection (Q1) |
| Chebyshev coeffs + exact 37-node projection | yes | no, but defect is pure truncation (measurable) | only ±x | yes | recommended baseline |
| Values at n nodes | composition needs off-grid evaluation, i.e. interpolation (same as above) | exact only for g mapping nodes to nodes (finite transformation monoid, units S_n) | permutations only | yes | **pointwise +,× are exact and associative** (ring ℝ[x]/(ω_n)) |
| Taylor jets at a fixed point (Bell) | yes, exact | yes | yes, if g′(0) ≠ 0 | no (local) | exact group, but maps need a common fixed point |
| Piecewise-linear monotone maps | no; breakpoints add up | yes (exact composition) | yes (homeomorphisms) | yes | re-knotting = truncation again; Thompson F is an exact subgroup |
| RQ-spline flows | no; a stack of K-bin splines ≠ one K-bin spline | yes (as a stack) | yes (analytic inverse) | yes | "composition = concatenation": the code grows linearly (free monoid) |
| Möbius maps of [-1,1] | yes, exact | yes | yes | yes | x ↦ (x+t)/(1+tx): 1 parameter, low expressivity |
| Time-1 flows of vector fields (Chebyshev coeffs of v) | exact within one-parameter subgroups (φ_s∘φ_t = φ_{s+t}) | via BCH otherwise | yes (φ_{−t}) | yes, if v(±1) = 0 | a group-capable function latent |
| Matrix/operator latent (Koopman, HAE, K_g) | yes | yes | yes | n/a | drifts off genuine composition operators (Q3) |

- **Möbius maps (derivation).** m_t(x) = (x+t)/(1+tx), |t| < 1, fixes ±1 and is an increasing bijection of [-1,1]. It satisfies m_s∘m_t = m_u with u = (s+t)/(1+st), and m_t(x) = tanh(artanh x + artanh t). So the additive group (ℝ, +) acts *exactly* on [-1,1] by smooth non-polynomial maps, conjugated to translation by artanh. Its Chebyshev coefficients decay geometrically (pole at −1/t).
  - *Stage-A implication:* when a data operation is a group (shifts, rotations), represent it either in a parameter like artanh t (an exact group) or as a matrix, not as polynomial composition.
- **Vector-field / flow latent (derivation).** Encode a map as the Chebyshev coefficients of a vector field v with v(±1) = 0, so the flow preserves [-1,1]. Group elements are exp(v), computed with a fixed-step ODE solver. Composition is exact along one-parameter subgroups and approximate (BCH) across them.
  - This is the natural "Lie-algebra" fix for (b). It keeps a function-space latent, makes inverses exact (φ_{−1}), and reduces the algebra problem to an ODE-accuracy problem.
- **Values at nodes add no exactness for composition.** Values at N+1 nodes and coefficients are related by an invertible DCT, so composition is no more exact in one than the other. The real gain of the values picture is exact pointwise algebra (+, ×, max) on the node set.
  - *Stage-A implication:* if Op ever includes multiplying or adding functions, compute it in values space.
- **Free-composition code as an honest baseline.** Representing a composite as the list of its factors (as flows do) is exact, but it defers the algebra to the decoder. It is a useful baseline for the zero-shot 3- and 4-step evaluation.

### Gaps
- I found no paper that compares these representations specifically as *latents for learned composition*.
- The NSF and Thompson-group pages were not fetched.
- The Möbius and flow constructions are my derivations. Their learnability and accuracy in stage A are untested.

## Q6. Practical: differentiable transforms, float32 vs float64, gradcheck

### Takeaway
At N = 8, implement the transforms as **small dense matrices** (37×9 and 9×37 buffers) plus an 8-step Clenshaw loop. This is exact, deterministic, trivially differentiable, and accurate to about 7e-8 in float32 ([E4]). Use torch-dct or torch.fft only for the large high-resolution references (261 or 2053 nodes), and compute those in float64 outside the graph. Run `gradcheck` in float64 only, at points away from non-smooth kinks. Never run the engine in bf16 or fp16.

### Cited Findings
- **torch-dct.** It implements the DCT with PyTorch's built-in FFT, so backpropagation works on CPU and GPU. It provides 1-D DCT-I (with its inverse) and 1-, 2- and 3-D DCT-II and their inverses. Latest version 0.1.6; requires torch ≥ 0.4.1. — [torch-dct on PyPI](https://pypi.org/project/torch-dct)
- **`torch.autograd.gradcheck` (PyTorch 2.15 docs).** "The default values are designed for input of double precision", and the check "will likely fail if input is of less precision, e.g., FloatTensor". Defaults are eps = 1e-6, atol = 1e-5 and rtol = 1e-3. `fast_mode` defaults to False and is "currently only implemented for R to R functions". — [PyTorch 2.15: gradcheck](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.gradcheck.gradcheck.html)
- **[E4] float32 accuracy.** The float32 engine (S·g → Clenshaw → A·values at 37 first-kind nodes) against the float64 exact projection: maximum coefficient error 6.6e-8 over 300 random pairs on the L1 boundary. Float32 machine epsilon is 1.2e-7. — local experiment.
- **Clenshaw bounds.** Rounding error is worst near ±1 (O(m²)), and the overhead is about d² log d. — [Barrio](https://link.springer.com/article/10.1023/A:1021993312929); [arXiv 2303.01492](https://arxiv.org/pdf/2303.01492)

### Inferences
- **Precision policy.** Under autocast, force the engine to float32. With bf16 (ε ≈ 7.8e-3), Markov-type amplification of up to N² = 64 per step would give O(50%) errors after a single composition (derivation).
- **Evaluating T_k(G).** Use the three-term recurrence or Clenshaw, which is stable for |G| < 1. Avoid cos(k·arccos G): the derivative of arccos, 1/√(1−G²), blows up as the latent approaches the L1 boundary, where |G| → 1−ε. That would make gradients ill-conditioned exactly where the constraint is active.
- **gradcheck targets.** Run it in float64 on:
  - (i) the engine with respect to f and g;
  - (ii) the "smooth L1 projection". Check it at points away from any |z_k| = 0 kinks; if the projection uses soft-thresholding or abs(), it is not differentiable there;
  - (iii) the LayerNorm → projection chain.
  - Use `fast_mode=True` for speed on these real-valued functions.
- **Unit tests worth writing (all exact identities).**
  - T_m∘T_n = T_{mn} for mn ≤ 8, to machine precision.
  - K_{a₁∘a₂} = K_{a₂}K_{a₁} for affine maps.
  - The 37-node engine equals the 65-node projection.
  - ℤ₂ symmetry: C(σz₁, σz₂) = σC(z₁, z₂) with σ: c_k ↦ (−1)^{k+1}c_k.
  - The range guard: max|S·g| < 1.
- **Gradient size.** The gradient of P_N(f∘g) with respect to g is proportional to f′(g). It can reach N²‖f‖ = 64 for high-frequency f, which is one more reason for the Lipschitz-type penalty (Q1).
- **Reproduction recipe for [E1]–[E4].** All four use numpy.polynomial.chebyshev. The exact reference for f∘g is `chebinterpolate(lambda x: chebval(chebval(x, g), f), 64)`. Latents are sampled as Gaussian coefficients (optionally scaled by 0.6^k) and rescaled to Σ|c_k| = 0.99. [E1] sweeps the node count, [E2] measures L1 and sup norms of P_N(f∘g), [E3] builds K_g column by column from P_N(T_j∘g), and [E4] runs the 37-node engine in float32. The script used was `C:\Users\Sean\AppData\Local\Temp\claude\2cab48da07431120\fda1d037-4150-4960-8381-625674850fcd\scratchpad\scripts\cheb_exp.py`; the scratchpad may be cleared.

### Gaps
- I did not check whether torch-dct's test suite runs gradcheck. Its own tests compare against scipy.
- PyTorch-native Chebyshev utilities (e.g. `torch.special.chebyshev_polynomial_t`) and their autograd support were not checked in this session.
- No benchmark was run of matmul against FFT crossover sizes on GPU. The "FFT pays off only for n ≳ 64" rule of thumb is untested.
