# Training and Evaluation Methodology for Composable Latent Spaces: Pitfalls and Implications for Stage A (Differentiable Chebyshev Homomorphic Autoencoder)

Sourcing key: **[V]** means the claim was checked against the source text in this session (Dec 2026). **[R]** means it was recalled from the cited primary source (URL given) but not re-fetched; spot-check it before quoting. Items under "Inferences" are my reasoning, including mathematical derivations specific to truncated Chebyshev composition. They are not literature results. Terminology: "k-step" means a composition of k operands (k−1 applications of C). The training triplets are k=2. Notation: f_z(t)=Σ_k z_k T_k(t) on [−1,1], and C(z1,z2)=trunc_N(f_{z1}∘f_{z2}) with N=8. The order of composition is the spec's choice; the arguments below hold for either order.

## Q1. Collapse in latent-prediction objectives: does stop-gradient prevent it, should E(x12) be detached, and what are the trivial solutions?

### Takeaway
Stop-gradient alone is neither necessary nor sufficient for this objective. The constant-collapse and identity-collapse configurations remain exact global minima of L_eq wherever the detach is placed. What removes them is the reconstruction and L_comp terms, as in Koopman autoencoders and the Homomorphism Autoencoder, which train latent-consistency losses with no stop-gradient. Keep sg on the target as the default, but ablate it. Add monitors and mild regularizers for the failure modes specific to truncated Chebyshev composition: absorbing constants, the identity (near which composition is approximately addition), the exactly closed affine subalgebra (which L_reg rewards), and shrinking scale.

### Cited Findings
- **SimSiam (Chen & He, arXiv 2020 / CVPR 2021):** without stop-gradient "the optimizer quickly finds a degenerated solution" and reaches the minimum possible loss of −1. The per-channel std of the ℓ2-normalized output z/‖z‖ falls to about 0. With stop-gradient it stays near 1/√d, the value expected for a zero-mean isotropic Gaussian. Linear-probe accuracy is 67.7±0.1 with stop-grad and 0.1 without [V]. The same paper's ablations report that removing the predictor also collapses [R]. — [SimSiam](https://arxiv.org/abs/2011.10566)
- **Tian, Chen & Ganguli (ICML 2021):** in BYOL/SimSiam, "predictor networks, stop-gradients, exponential moving averages, and weight decay all come into play" in avoiding collapse. DirectPred sets a linear predictor directly from input statistics and matches 2-layer nonlinear predictors on ImageNet. It beats a trained linear predictor by 2.5% at 300 epochs and by 5% at 60 epochs [V]. Their linear-network analysis also indicates that weight decay and a relatively fast-learning predictor matter [R]. — [Tian et al. 2021](https://arxiv.org/abs/2102.06810)
- **Zhang et al. (ICLR 2022)** decompose the SimSiam gradient into "center" and "residual" components to explain how collapse is avoided without negatives (title [V], content [R]). — [How does SimSiam avoid collapse](https://arxiv.org/abs/2203.16262). A related 2023 analysis argues that feature normalization (a cosine-type loss) is itself part of what prevents collapse in non-contrastive dynamics (title [V], claim [R]). — [Feature Normalization Prevents Collapse](https://arxiv.org/abs/2309.16109)
- **BYOL (Grill et al., NeurIPS 2020):** an online network plus a predictor regresses an EMA target network, with no negatives [R]. — [BYOL](https://arxiv.org/abs/2006.07733). **I-JEPA (Assran et al., CVPR 2023):** a predictor regresses EMA target-encoder embeddings of masked blocks [R]. — [I-JEPA](https://arxiv.org/abs/2301.08243)
- **VICReg (Bardes, Ponce & LeCun, ICLR 2022):** explicit variance (a hinge on per-dimension std across the batch), covariance (penalizes off-diagonal covariance) and invariance terms. It avoids collapse without stop-gradient, a predictor or weight sharing. The default weights are about 25/25/1 [R]. — [VICReg](https://arxiv.org/abs/2105.04906)
- **SIE (Garrido, Najman & LeCun, ICML 2023):** an equivariant predictor that receives transformation parameters concatenated with the embedding "can simply choose to ignore the transformation parameters". This is "accompanied by a collapse to the identity of the predictor, since solving the invariant task is easier than learning equivariant representations", and it happened for every method tested with that predictor. The fix is a hypernetwork predictor with no bias, so the transformation cannot be ignored. Anti-collapse uses VICReg variance and covariance terms with λ_inv=λ_V=10, λ_equi=4.5 and λ_C=1. An optional variance term on the predictor output stabilizes training; without it some runs fall back to VICReg-like (invariant) behaviour [V]. — [SIE](https://arxiv.org/abs/2302.10283)
- **Dimensional collapse:** embeddings can collapse into a low-dimensional subspace without collapsing completely. It is diagnosed from the singular-value spectrum of the embedding covariance [R]. — [Jing et al., ICLR 2022](https://arxiv.org/abs/2110.09348). Effective rank ("RankMe") serves as a label-free quality monitor [R]. — [Garrido et al., ICML 2023](https://arxiv.org/abs/2210.02885)
- **Homomorphism Autoencoder (Keurti et al., ICML 2023):** the loss is L_rec + γ·L_pred, with a Euclidean latent-prediction loss ‖h(o_t) − (∏ρ(g_i))h(o_1)‖². No stop-gradient is mentioned. The paper says that minimizing the prediction loss alone over arbitrary ρ "can lead to the trivial representation", and that reconstruction is added "to prevent the representation to collapse into a trivial solution". Its Proposition 1 proof uses the 0-step reconstruction loss to argue that the encoder must be injective [V]. — [HAE](https://arxiv.org/html/2207.12067v3)
- **Koopman AE (Lusch, Kutz & Brunton, Nature Communications 2018):** L = α1(L_recon + L_pred) + L_lin + α2·L_∞ + α3‖W‖². The linearity loss is L_lin = mean_m MSE(φ(x_{m+1}) − K^m φ(x_1)). It is a latent-consistency loss with gradients through both sides and no stop-gradient, and reconstruction keeps the latents from collapsing [V]. — [Lusch et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6251871)
- **DreamerV3 (Hafner et al.; arXiv v2 2024):** it uses both detach directions with different weights. The dynamics loss L_dyn = max(1, KL[sg(q)‖p]) trains the predictor. The representation loss L_rep = max(1, KL[q‖sg(p)]) trains representations "to become more predictable". The weights are β_pred=1, β_dyn=1 and β_rep=0.1. Free bits clip both terms below 1 nat "to avoid a degenerate solution where the dynamics are trivial to predict" but no longer retain information about the input. The paper says "combining free bits with a small representation loss resolves this dilemma" [V]. — [DreamerV3](https://arxiv.org/html/2301.04104v2)
- **C-SWM (Kipf, van der Pol & Welling, ICLR 2020):** a latent transition model trained with a contrastive hinge. Its appendix shows that a full triplet hinge can be minimized by inflating embedding norms, a trivial solution. With that variant, 10-step H@1 on 2D Shapes drops from 99.9% to 12.6–18.7% (averaged over 4 runs) [V, via search excerpt of the paper]. — [C-SWM](https://arxiv.org/abs/1911.12247). Latent transition losses without negatives admit the trivial embedding that maps every state to one point [R]. — [van der Pol et al. 2020](https://arxiv.org/abs/2002.11963)
- **Sobal et al. 2022:** JEPA world models trained with VICReg-type objectives favour slowly varying features [R]. — [JEPA slow features](https://arxiv.org/abs/2211.10831)
- **LeJEPA (Balestriero & LeCun, Nov 2025):** SIGReg pushes embeddings toward an isotropic Gaussian. The authors claim this removes collapse without stop-gradient, teacher–student networks or EMA. These are the authors' claims; I found no independent replication [V, abstract level]. — [LeJEPA](https://arxiv.org/abs/2511.08544)
- **Yao, Li & Liu (Apr 2026):** a minimal theoretical model in which a shared projection head plus stop-gradient "enables non-collapsed solutions" under "frustration" (samples that cannot be fit consistently). It is a theory paper and does not test the stage-A setting [V, abstract]. — [Minimal model of representation collapse](https://arxiv.org/abs/2604.09979)

### Inferences
1. **Exact trivial minima of L_eq under truncated Chebyshev composition (derived mathematically, independent of the sg placement):**
   - (a) *Constants are left-absorbing.* If f_{z1} ≡ a, then C(z1, ·) = a. If E(x) ≡ a, then L_eq = 0 and L_reg is minimal.
   - (b) *The identity e1 (f(t)=t) is a two-sided identity and is idempotent.* If E(x) ≡ e1, then L_eq = 0.
   - (c) Since deg(f∘f) = deg(f)², the only exact polynomial idempotents are constants and the identity.
   - (d) *Near-identity linearization.* If f = t+δ1 and g = t+δ2, then f∘g = t + δ1 + δ2 + δ1'·δ2 + O(δ²). In a small-perturbation code around e1, Chebyshev composition behaves like the **additive** composer, so L_eq is small to second order while non-commutativity goes unlearned. Near constants, C becomes insensitive to its second argument. This is the analogue of SIE's "predictor ignores the transformation".
   - (e) *Exactly closed subalgebra.* Degree-≤1 (affine) maps compose with no truncation error and are exactly associative: (a1+b1t)∘(a2+b2t) = (a1+b1a2) + b1b2·t. **L_reg = Σk²c_k² actively rewards this subalgebra**, since the k≥2 coefficients cost 4 to 64 times more. Dimensional collapse onto 2 of the 9 coefficients per channel is therefore a plausible attractor.
   - (f) *Scale shrinkage.* L_eq is an unnormalized squared distance, so pulling all latents toward a common point lowers it. Once the LayerNorm is removed (it is already known to break closure), nothing in the spec fixes the latent scale except the projection.
   - (g) *Invariant-feature collapse.* A channel that uses only c_0 satisfies C(z1,z2)=z1, so L_eq only requires E(x12)=E(x1). The encoder can push into such channels any information that Op preserves, which is the analogue of Sobal's slow features.
2. **What prevents these in the spec.** L_rec on x1, x2 and x12 rules out (a) and (b) globally, by the HAE injectivity argument. L_comp rules out pure (g), because D(E(x1)) ≠ x12. Neither rules out (d), (e) or (f) when D can decode from a low-dimensional or small-scale code. So monitors and mild regularizers are needed.
3. **Where to put the detach.** C has **no parameters**. In BYOL and SimSiam the sg asymmetry is paired with a *learnable* predictor, which Tian et al. identify as essential. That evidence therefore does not transfer directly. The claim that "the detach is mandatory to prevent collapse" is not established for a reconstruction-anchored objective: HAE and Lusch use none.
   - *sg on the target (current spec):* gradients reach E only through x1 and x2. This is the analogue of DreamerV3's L_dyn. It is a reasonable default.
   - *sg on the prediction (gradient only into E(x12)):* this is the analogue of DreamerV3's L_rep. It moves targets toward "easy-to-predict" codes, and DreamerV3 needed free bits plus a 0.1 weight to stop that from going degenerate. It is risky on its own.
   - *Neither:* fine when the reconstruction weight is sufficient (Lusch, HAE), but most exposed to (f).
   - **Design: KEEP sg(target) as the default. CHANGE "mandatory" to "default, ablated". ADD an ablation grid {sg-target, sg-prediction, none, asymmetric 1:0.1} with ≥5 seeds each, reporting the monitors below. OPTIONAL: an EMA target encoder (BYOL/I-JEPA style) if L_eq oscillates.**
4. **ADD collapse monitors, logged every few hundred steps (all cheap):**
   - per-coefficient std across the batch, grouped by degree k;
   - effective rank (RankMe) of the flattened z;
   - mean ‖z‖₁ and the fraction of samples near the bound;
   - the fraction of energy in k≥2;
   - distance to the nearest constant and to e1;
   - ‖∂C/∂z2‖ on data;
   - the commutator ‖C(z1,z2) − C(z2,z1)‖ against the ground-truth non-commutativity;
   - L_eq normalized by the detached target variance (an R²-style score).
5. **Regularizers (heuristics).**
   - (i) A VICReg-style variance *floor*, rescaled to be feasible inside the L1 ball. VICReg's target std of 1 is impossible when Σ|z_k| ≤ 1. Apply it to pre-projection activations, or per degree with decaying targets.
   - (ii) Skip VICReg's covariance term. The true Chebyshev coefficients of a function family are naturally correlated, so decorrelating them fights the algebra.
   - (iii) Make L_eq scale-free: divide it by sg(batch variance of E(x12)).
   - (iv) Consider a DreamerV3-style floor max(L_eq, τ), with τ set near the measured truncation floor (see Q3).

### Gaps
- I found no paper that analyzes collapse with a *weight-free, nonlinear (polynomial-composition)* predictor. The trivial minima in Inferences 1(a)–(g) are derived here, not validated empirically.
- SimSiam's predictor-removal ablation and the finer points of Tian et al. (predictor learning rate, weight decay) were recalled rather than re-verified from the full text.
- I found no empirical evidence on whether L_comp alone, without L_eq, produces a homomorphic latent. This needs a stage-A ablation.

## Q2. Multi-term loss balancing, gradient clipping, and bounded latent projections

### Takeaway
Large controlled studies find that adaptive multi-task optimizers (GradNorm, PCGrad, uncertainty weighting and the like) rarely beat tuned fixed weights. Use scale-free losses with fixed weights and a criterion-based reconstruction-first warmup (Lusch pretrained a plain AE first), and consider a free-bits floor on L_eq. Treat the adaptive schemes as ablations. Uncertainty weighting is actively dangerous for a loss whose global minimum is a collapse. For the bound, a smooth radial *softsign* squashing has better gradient behaviour than hard L1 projection or tanh. Monitor saturation either way.

### Cited Findings
- **Xin et al. (NeurIPS 2022):** "MTO methods do not yield any performance improvements beyond what is achievable via traditional optimization approaches" (that is, a weighted sum of task losses) [V, abstract]. — [Do current MTO methods help?](https://arxiv.org/abs/2209.11379)
- **Kurin et al. (NeurIPS 2022):** unitary scalarization combined with standard regularization and stabilization matches or beats specialized multi-task optimizers. The authors suggest the specialized methods act mainly as regularizers [R]. — [In defense of unitary scalarization](https://arxiv.org/abs/2201.04122)
- **Kendall, Gal & Cipolla (CVPR 2018):** weight each task by a learned homoscedastic uncertainty, L = Σ L_i/(2σ_i²) + log σ_i, derived from Gaussian likelihoods [R]. — [Uncertainty weighting](https://arxiv.org/abs/1705.07115)
- **GradNorm (Chen et al., ICML 2018):** adapts loss weights so that gradient norms at a shared layer match targets set by each task's relative inverse training rate, with an asymmetry hyperparameter α [R]. — [GradNorm](https://arxiv.org/abs/1711.02257)
- **PCGrad (Yu et al., NeurIPS 2020):** when two task gradients have negative cosine similarity, each is projected onto the normal plane of the other. It needs one backward pass per task [R]. — [PCGrad](https://arxiv.org/abs/2001.06782)
- **Lusch et al. 2018:** the pendulum and fluid-flow models were "pretrained for 5 minutes as plain autoencoders" before the full loss was switched on. Loss weights spanned many orders of magnitude: α1 ∈ {0.1, 0.001}, α2 ∈ {10⁻⁷, 10⁻⁹} and α3 ∈ {10⁻¹³ … 10⁻¹⁵} [V]. — [Lusch et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6251871)
- **DreamerV3:** free-bits floors on the latent-consistency losses, and symlog on decoder targets "to prevent large inputs and large reconstruction gradients" [V]. — [DreamerV3](https://arxiv.org/html/2301.04104v2)
- **Zhang, He, Sra & Jadbabaie (ICLR 2020):** gradient clipping provably speeds up optimization under (L0,L1)-smoothness, where local smoothness grows with the gradient norm, and that condition is observed in neural-network training [R]. — [Why clipping accelerates training](https://arxiv.org/abs/1905.11881)
- **Duchi et al. (ICML 2008):** exact Euclidean projection onto the L1 ball by sorting (O(n log n)) or in expected linear time. It is soft-thresholding with a data-dependent threshold [R]. — [Duchi et al. 2008](https://stanford.edu/~jduchi/projects/DuchiShSiCh08.pdf)
- **Sparsemax (Martins & Astudillo, ICML 2016):** the Euclidean projection onto the simplex has Jacobian Diag(s) − ssᵀ/|S|, with s the support indicator. Coordinates thresholded to zero get **zero gradient** [R]. — [Sparsemax](https://arxiv.org/abs/1602.02068)
- **Glorot & Bengio (AISTATS 2010):** tanh saturates. Softsign, x/(1+|x|), has polynomial rather than exponential tails and saturates more gently in deep networks [R]. — [Glorot & Bengio 2010](https://proceedings.mlr.press/v9/glorot10a.html)
- **Bound rationale:** |T_k(t)| ≤ 1 on [−1,1], so Σ|c_k| ≤ 1 implies ‖f‖∞ ≤ 1. The function's range then lies inside the domain and composition is well defined. This is standard Chebyshev theory [R]. — [Trefethen, ATAP](https://people.maths.ox.ac.uk/trefethen/ATAP/)

### Inferences
1. **KEEP the warmup and make it criterion-based.** Ramp λ_eq and λ_comp linearly over a few thousand steps once L_rec plateaus (for example, its relative improvement over 1k steps drops below 1%), rather than after a fixed step count. Lusch's AE pretraining is the precedent.
2. **CHANGE every loss to be scale-free.** Use L_eq/sg(Var_batch E(x12)) and L_rec/Var(x). Then O(1) weights mean something, and a log-grid search over λ ∈ {0.1, 0.3, 1, 3, 10} is cheap. Tune on 2-step validation only (see Q3).
3. **AVOID Kendall uncertainty weighting on L_eq.** The effective weight 1/(2σ²) grows as L_eq → 0, so it amplifies whichever loss is easiest to drive to zero. For L_eq that is the collapse direction (Q1, Inference 1). The scheme assumes a noise floor that L_eq does not have. If you use it anyway, clamp σ from below.
4. **GradNorm and PCGrad only as ablations.** The model is tiny, so a 3–4× backward cost is affordable. Log the cosine similarity between ∇L_eq, ∇L_rec and ∇L_comp at the last shared encoder layer first. If the cosines are mostly ≥0, PCGrad does nothing and is not worth adding.
5. **Use a floor and a small L_reg.** Apply max(L_eq_norm, τ), with τ set near the oracle truncation floor (Q3). Pushing L_eq below what truncation allows only rewards the exactly closed affine or identity subalgebras. Keep λ_reg small and watch the per-degree energy, because L_reg pulls toward the affine subalgebra. Note that ‖f'‖∞ ≤ Σ k²|c_k|, since |T_k'| ≤ k² on [−1,1]. An L1 form Σk²|c_k| therefore *bounds the Lipschitz constant* of each latent function, which is the per-step error amplification factor (Q3). That is a principled reason to keep a version of L_reg, so reframe it as Lipschitz control rather than generic smoothness.
6. **KEEP global-norm clipping.** Composition makes C a polynomial of degree up to N² in the encoder outputs, a textbook (L0,L1)-smooth case. Log the pre-clip norm and the fraction of steps clipped. If more than about half the steps are clipped, lower the learning rate instead of relying on clipping (a heuristic).
7. **Choice of bounding map (derived from derivatives):**
   - **Hard L1 projection (Duchi):** exact but piecewise linear. Coefficients projected to 0 get zero gradient ("dead coefficients", as in sparsemax), and at the boundary the radial gradient component is removed. gradcheck will fail at the kinks, so test away from them.
   - **Radial clip** z·min(1, r_max/‖z‖₁): not smooth at the boundary, and the radial gradient is zero outside the ball.
   - **tanh radial** z·r_max·tanh(r)/r: the radial derivative is about sech²(r) ≈ 4e^{−2r}, so it vanishes *exponentially*.
   - **Softsign radial** z·r_max/(1+r), with r = Σ√(z_k²+δ²) a smoothed L1 norm: the radial derivative is r_max/(1+r)², a *polynomial* decay. It is C^∞ and gives a strict inequality automatically, so ε can be tiny. Directional (tangential) gradients are preserved. **RECOMMENDED**, together with a small penalty (r − r0)₊² that keeps pre-projection norms out of saturation. Log the fraction of samples with ‖z‖₁ > 0.95·r_max.
8. **Representational limit to note.** The L1-ball condition is *sufficient, not necessary* for ‖f‖∞ ≤ 1. It excludes valid functions with sup-norm ≤ 1 but coefficient L1 norm > 1, such as steep or near-discontinuous maps. That is acceptable for stage A, but it is a constraint on which Ops can be represented.

### Gaps
- I found no evaluation of GradNorm, PCGrad or uncertainty weighting on equivariance or latent-consistency objectives specifically. The evidence comes from supervised multi-task benchmarks.
- I found no empirical comparison of L1 projection, tanh and softsign as latent bounding maps. The recommendation rests on derivative analysis and on Glorot & Bengio's activation-level finding.

## Q3. Rigorous evaluation of zero-shot multi-step composition: compounding error, baselines, parameter matching and statistics

### Takeaway
"Train short, test long" is established practice. HAE trains on 2-step paths and tests on 128-step rollouts, reporting medians and IQR over 50 seeds; Koopman AEs report a "prediction horizon". A skeptical reviewer will still want more:
- an error-vs-k curve with explicit *floors* (a re-encode floor and an oracle truncation floor);
- scale-free latent metrics and ranking metrics (H@1/MRR, as in C-SWM and SIE) alongside MSE;
- an **exactly associative, zero-parameter matrix composer** as the key baseline;
- equal tuning budgets and ≥10 paired seeds;
- bootstrap CIs and paired tests with multiplicity correction;
- checkpoint selection on 2-step validation only.

### Cited Findings
- **HAE (Keurti et al., ICML 2023):** "The HAE is trained on 2-step paths" and is tested "on a hold-out set of 128-step trajectories". It reports step-wise reconstruction loss as medians and IQR over 50 seeds, and the SO(3) experiment as mean±std over 20 seeds. Baselines are an "unstructured" learned transition z_{t+1}=h(z_t,a_t) and a Givens-rotation (matrix) composer following Quessard et al. 2020 [V]. — [HAE](https://arxiv.org/html/2207.12067v3); [Quessard et al. 2020](https://arxiv.org/abs/2002.06991) [R]
- **Lusch et al. 2018:** trained with an S_p=30-step prediction loss. Pendulum accuracy is reported as a *prediction horizon*: models are simulated forward until "the relative error reaches 10%", and the horizon "deteriorates as the energy of the initial condition increases" [V]. — [Lusch et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6251871)
- **C-SWM:** latent-space ranking metrics H@1 and MRR at 1, 5 and 10 prediction steps, averaged over 4 runs [V, search excerpt]. — [C-SWM](https://arxiv.org/abs/1911.12247). **Biza, van der Pol & Kipf 2021:** evaluation details matter a lot. In one test, making two objects immovable dropped the baseline's 10-step H@1 from 100% to 12% [V, search excerpt]. — [Negative sampling in C-SWM](https://arxiv.org/abs/2107.11676)
- **SIE:** equivariance is evaluated with MRR, H@k and PRE ("Prediction Retrieval Error") over a nearest-neighbour graph. SIE reaches validation PRE 0.29 against 0.48 for EquiMod [V]. — [SIE](https://arxiv.org/abs/2302.10283)
- **PlaNet (Hafner et al., ICML 2019):** "latent overshooting" is a multi-step prediction objective applied in latent space [R]. — [PlaNet](https://arxiv.org/abs/1811.04551)
- **Lambert, Pister & Calandra 2022:** the system's own dynamics matter most for the shape and size of compounding long-horizon error [V, search summary]. — [Compounding errors](https://arxiv.org/abs/2203.09637)
- **Benechehab et al. 2024:** a weighted multi-horizon MSE beats one-step training across environments. In pure batch RL, however, the gains were marginal and appeared only for small horizons [V, search summary]. — [Multi-step loss](https://arxiv.org/abs/2402.03146)
- **Venkatraman, Hebert & Bagnell (AAAI 2015, "DaD"):** one-step training mismatches multi-step test-time use and errors compound. The fix trains on the model's own rollouts [R]. — [DaD](https://ojs.aaai.org/index.php/AAAI/article/view/9590)
- **Azencot et al. (ICML 2020):** enforcing backward/forward consistency in Koopman AEs improves long-horizon stability [R]. — [Consistent Koopman AE](https://arxiv.org/abs/2003.02236)
- **Compositional and length generalization:**
  - SCAN's length split exposes the failure of seq2seq models to generalize to longer compositions [R]. — [Lake & Baroni, ICML 2018](https://arxiv.org/abs/1711.00350)
  - The "productivity" test of compositionality [R]. — [Hupkes et al., JAIR 2020](https://arxiv.org/abs/1908.08351)
  - CFQ's MCD splits maximize compound divergence while keeping the atom distribution similar [R]. — [Keysers et al., ICLR 2020](https://arxiv.org/abs/1912.09713)
  - Length-generalization deficits persist regardless of model scale [R]. — [Anil et al., NeurIPS 2022](https://arxiv.org/abs/2207.04901)
- **Statistics:**
  - Agarwal et al. (NeurIPS 2021) advocate "reporting interval estimates of aggregate performance", performance profiles and the IQM, and warn that point estimates from few runs lead to "substantial discrepancies" in conclusions. They ship the rliable library [V]. — [Statistical precipice](https://arxiv.org/abs/2108.13264)
  - Two sets of 5 seeds of the *same* algorithm can produce significantly different learning curves [R]. — [Henderson et al., AAAI 2018](https://arxiv.org/abs/1709.06560)
  - Colas et al. recommend Welch's t-test, bootstrap CIs and power analysis to choose the number of seeds [R]. — [Colas et al. 2018](https://arxiv.org/abs/1806.08295)
  - Bouthillier et al. recommend randomizing all sources of variance (data split, initialization, data order, hyperparameter search) [R]. — [Bouthillier et al., MLSys 2021](https://arxiv.org/abs/2103.03098)
  - Well-tuned baselines can beat newer architectures, so unequal tuning budgets confound comparisons [R]. — [Melis et al., ICLR 2018](https://arxiv.org/abs/1707.05589); [Lucic et al., NeurIPS 2018](https://arxiv.org/abs/1711.10337)
  - In disentanglement, the random seed and hyperparameters matter more than the choice of model [R]. — [Locatello et al., ICML 2019](https://arxiv.org/abs/1811.12359)
- **Markov brothers' inequality:** |p'(t)| ≤ n²‖p‖∞ on [−1,1] for a polynomial of degree n [R]. — [Markov brothers' inequality](https://en.wikipedia.org/wiki/Markov_brothers%27_inequality)

### Inferences
1. **Expected shape of compounding error (derived).** Write the latent of step k as exact plus error.
   - For an inner perturbation δ: f∘(g+δ) − f∘g ≈ f'(g)·δ, with ‖f'‖∞ ≤ Σk²|c_k| ≤ N²‖f‖∞ = 64 for N=8.
   - For an outer perturbation δf: ‖δf∘g‖ ≤ ‖δf‖∞ ≤ ‖δf‖₁.
   - Hence e_{k+1} ≲ L·e_k + ε_trunc + ε_enc, where L is the Lipschitz constant of the encoded functions. Errors grow **geometrically** when L>1 and roughly **linearly** when L≈1.
   - **Report** the fitted growth factor of log e(k) against k, compared with the measured Lipschitz constants of encoded latents. This ties L_reg (in its Lipschitz form, Q2) directly to the zero-shot claim.
2. **ADD a metric suite:**
   - *Latent error:* e_lat(k) = E‖Ĉ_k − E(x_{1:k})‖² / tr Cov(E(x)), where Ĉ_k composes the encodings. Report both bracketings for k≥3 and the associativity defect ‖C(C(a,b),c) − C(a,C(b,c))‖.
   - *Output error:* e_out(k) = E‖D(Ĉ_k) − x_{1:k}‖² / Var(x).
   - *Floors:* (i) the **re-encode floor** r(k) = E‖D(E(x_{1:k})) − x_{1:k}‖², which is encoder/decoder error on OOD targets; (ii) the **oracle truncation floor** t(k), which composes the *ground-truth* Chebyshev coefficients with C and compares against the exact x_{1:k}. Report the excess over the floors or the ratio to them. Without floors, a reviewer cannot separate algebra error from truncation or decoder error.
   - *Ranking:* H@1 and MRR of Ĉ_k against a candidate set of encodings. These are scale-invariant, and collapsed codes score at chance.
   - *Composition horizon:* the largest k with relative error < 10%, following Lusch.
   - *Tails:* median plus 90th and 99th percentile per example, because worst-case amplification is large.
3. **Splits:**
   - (i) **k-OOD:** k = 3 and 4, and extend to 6–8 if ground truth is cheap. Synthetic composition makes it cheap.
   - (ii) **Pair-OOD (MCD-style):** hold out specific primitive pairs that are never composed in training, although each primitive is seen.
   - (iii) **Range-OOD:** the composites x_{1:k} have more high-degree content than the training inputs. Quantify this with coefficient spectra, and stratify results by how much energy the exact composite has beyond degree 8.
   - Note that k=3 confounds algebra error with *encoder* OOD error on x_{123}. e_lat depends on E(x_{123}), which is out of distribution for E. That is why both latent and output metrics, plus floors, are needed.
4. **ADD baselines at equal latent dimension (9 coefficients per channel), each iterated k−1 times at test:**
   - **Additive composer** z1+z2. It is commutative and is the near-identity limit of C (Q1, 1(d)). If the Chebyshev model ≈ additive in distribution, the model is in the linearized regime.
   - **Matrix composer:** reshape 9 = 3×3 per channel and compose by matmul. It has zero parameters and is exactly associative, closed and non-commutative, with an exactly matched latent size. This is the **strongest skeptic baseline**: if it matches the Chebyshev model, the Chebyshev structure adds nothing beyond associativity. It needs norm control (spectral-norm bounding) to keep boundedness. HAE and Quessard use the same group-representation idea.
   - **Bilinear composer:** a learned tensor W with z12 = W(z1,z2).
   - **MLP composer:** unstructured, HAE's baseline. It must be trained with the same L_eq/L_comp/sg so it is not handicapped.
   - **Oracle:** ground-truth coefficients composed with C (the truncation floor), and with *exact* untruncated composition.
   - **Trivial:** copy E(x1), and the batch mean.
   - **Ablations:** no L_eq; no L_comp; no L_reg; a frozen random encoder with a trained decoder.
5. **Parameter matching (CHANGE "parameter-matched" into an explicit protocol):**
   - (a) identical latent dimensionality and decoder;
   - (b) total trainable parameters within about ±10%, achieved by widening the encoder of the weight-free models (Chebyshev, matrix, additive) to absorb the MLP composer's parameter count. Also report the opposite direction (a shrunken MLP-composer encoder);
   - (c) **equal hyperparameter-search budget**: same number of trials and the same search space for shared hyperparameters (Melis; Lucic);
   - (d) report FLOPs per composition.
6. **Seeds and tests:**
   - Use a paired design: the same data seed and test set for each seed index across models.
   - Use n ≥ 10 seeds; runs take minutes (Q6).
   - Note that the exact two-sided Wilcoxon signed-rank test with n=5 pairs has a minimum p of 2/32 = 0.0625. **Five seeds can never reach p<0.05.** You need n≥6, and 10 is recommended.
   - Report the mean and IQM with stratified or percentile bootstrap 95% CIs (rliable), plus the probability of improvement.
   - Apply Holm–Bonferroni across the (baseline × k) comparisons.
   - Plot per-seed points.
7. **Hygiene for the zero-shot claim:** select checkpoints and hyperparameters on the **2-step validation set only**. Selecting on 3- or 4-step error leaks the test, which matters because Locatello shows how strongly seeds and hyperparameters drive results. Fix the k values and metrics in writing before running.
8. **Optional training condition:** a multi-step loss (Lusch, PlaNet overshooting, Benechehab). Keep it as a *separate* condition, because it makes 3-step evaluation no longer zero-shot. The gap between the two conditions measures how much the built-in algebra buys.

### Gaps
- I found no standard benchmark or protocol for zero-shot multi-step composition in *learned function-space algebras*. The protocol above is synthesized from world-model, Koopman, equivariant-SSL and compositional-generalization practice.
- C-SWM metric definitions and numbers come from search excerpts, not a direct read of the PDF.
- I found no evidence on what seed count a reviewer expects for this specific kind of claim. The power-analysis approach (Colas) is the principled route, run after pilot variances are measured.

## Q4. Measuring homomorphism quality directly: equivariance error, probing, and identifiability up to conjugation

### Takeaway
Measure the homomorphism in latent space without ground truth: normalized equivariance error, associativity defect, identity and absorbing-element tests, commutator fidelity, and sensitivity to the second argument. Compare with ground truth only through *conjugation-invariant* quantities or after minimizing over the symmetry group. Any automorphism of the composition semigroup (f ↦ φ⁻¹∘f∘φ) produces an equally valid encoder. Linear probes need control tasks, and CKA-style comparisons are invariant only to orthogonal transforms and isotropic scaling.

### Cited Findings
- **Gruver et al. (ICLR 2023):** the Lie derivative measures learned equivariance locally, layer by layer, for continuous transformations [R]. — [Lie derivative](https://arxiv.org/abs/2210.02984)
- **Higgins et al. 2018:** defines disentangled representations through the decomposition of a symmetry group acting on the world; representations are treated as group actions [R]. — [Towards a definition of disentanglement](https://arxiv.org/abs/1812.02230)
- **HAE** assesses its learned group structure mainly qualitatively. It uses 2D random projections showing a toroidal topology, checks that ρ(id) = I₈ and that generators act on distinct subspaces, and shows PCA traversals. It does **not** use linear probes or change-of-basis-invariant tests [V]. — [HAE](https://arxiv.org/html/2207.12067v3)
- **Linear probes** [R]: [Alain & Bengio 2016](https://arxiv.org/abs/1610.01644). **Control tasks and "selectivity"**, which show that expressive probes can memorize, so accuracy should be reported relative to a control [R]: [Hewitt & Liang, EMNLP 2019](https://arxiv.org/abs/1909.03368)
- **CKA** is invariant to orthogonal transformations and isotropic scaling but *not* to arbitrary invertible linear transforms [R]. — [Kornblith et al., ICML 2019](https://arxiv.org/abs/1905.00414)
- **Unsupervised disentanglement** is not identifiable without inductive biases or supervision [R]. — [Locatello et al., ICML 2019](https://arxiv.org/abs/1811.12359)
- **SIE's PRE** compares the *ground-truth transformation* of the nearest neighbour of the prediction with the target transformation. That makes it a symmetry-aware, retrieval-based metric [V]. — [SIE](https://arxiv.org/abs/2302.10283)

### Inferences
1. **Identifiability (derived).** For any invertible φ:[−1,1]→[−1,1], the map f ↦ φ⁻¹∘f∘φ preserves composition. Within degree ≤ N, φ(t) = −t preserves degree exactly: −f(−t) has coefficients (−1)^{k+1}c_k, because T_k(−t) = (−1)^k T_k(t). So even a perfect E is at best identified **up to this per-channel sign pattern**. Channels may also be permuted if C acts per channel and D can absorb the permutation. Nonlinear φ create *approximate* ambiguities on restricted function families. **Coefficient-level comparisons against ground truth must minimize over these symmetries.**
2. **Conjugation-invariant ground-truth checks (standard dynamical-systems facts).**
   - The *number of fixed points* and the *multipliers f'(p) at fixed points* are invariant under smooth conjugation.
   - Composition-table consistency is also invariant: does C(E(a),E(b)) retrieve E(a∘b) as its nearest neighbour (H@1/MRR)?
3. **ADD direct tests that need no ground truth:**
   - normalized equivariance R²_eq = 1 − e_lat(2) on held-out triplets;
   - associativity defect on encoded triples, compared with the same defect on oracle coefficients (the truncation-induced baseline);
   - identity test: inputs whose ground truth is the identity map should encode near e1, and constant maps should encode to constants;
   - commutator fidelity: the correlation between ‖C(z1,z2) − C(z2,z1)‖ and the ground-truth non-commutativity, which detects the additive/linearized regime;
   - ‖∂C/∂z2‖ on data, which detects near-constant left arguments.
4. **Probing protocol.**
   - Fit *linear* probes from z to ground-truth coefficients or to function values on a grid, after symmetry alignment. Report R² per degree k.
   - Run the same probe on a randomly initialized encoder as a control and report selectivity.
   - Avoid MLP probes: they measure information content, not structure.
5. **If the data are synthetic functions with known coefficients, use the strongest test:** directly regress E(x) on the true coefficients modulo the sign-flip symmetry. Also report the "encode ground truth" consistency ‖E(x) − c_true(x)‖ per degree.

### Gaps
- I found no literature on identifiability for latents that live in a *function-composition* algebra, such as Chebyshev coefficient semigroups. Points 1 and 2 are derived here.
- The Lie derivative applies to continuous group actions. Its adaptation to a discrete Op over a function family is not covered in the literature I found.

## Q5. Restricting decoder capacity to force structure into the latent, versus the model routing around the latent

### Takeaway
The posterior-collapse literature (Bowman 2016; VLAE 2017; Alemi 2018) shows that powerful decoders can make latents uninformative, and that restricting decoder capacity or receptive field forces information into the latent. Stage A is a *deterministic* AE in which D sees only z, so the latent cannot be bypassed entirely. The real risks are different:
- (i) D absorbs algebra error: it decodes C(E1,E2) and E(x12) to the same output, so L_comp passes while L_eq fails;
- (ii) a too-weak D lets L_rec dominate, pushes E into decoder-friendly but algebra-hostile coordinates, and puts every composer at the same decoder floor.

"Capacity-limited" is a heuristic. Replace it with a capacity sweep and decoder-independent latent metrics. If the inputs are sampled function values, use a **weight-free analytic Chebyshev-evaluation decoder**.

### Cited Findings
- **Bowman et al. (CoNLL 2016):** a VAE with an LSTM decoder learns to ignore the latent. KL annealing and word dropout, which weakens the decoder, counteract this [R]. — [Bowman et al.](https://arxiv.org/abs/1511.06349)
- **Chen et al. (ICLR 2017, VLAE):** autoregressive decoders can model data without using the latent. Restricting the decoder's receptive field forces the latent to encode global structure [R]. — [VLAE](https://arxiv.org/abs/1611.02731)
- **Alemi et al. (ICML 2018):** in the rate–distortion view, the same ELBO is achievable at different rates, and powerful decoders can reach good ELBO at near-zero rate [R]. — [Fixing a Broken ELBO](https://arxiv.org/abs/1711.00464)
- **Ghosh et al. (ICLR 2020, RAE):** deterministic AEs with decoder regularization (L2, gradient penalty, spectral normalization) produce smooth, well-structured latent spaces [R]. — [RAE](https://arxiv.org/abs/1903.12436)
- **HAE's reconstruction term** decodes *predicted* latents: L_rec sums ‖o_t − d((∏ρ(g_i))h(o_1))‖ over t, including t=1. This is the direct analogue of L_comp [V]. — [HAE](https://arxiv.org/html/2207.12067v3)
- **DreamerV3** describes the related degenerate case: representations that are "trivial to predict" but carry no information, prevented with free bits plus a small representation loss [V]. — [DreamerV3](https://arxiv.org/html/2301.04104v2)

### Inferences
1. **Detecting routing-around (ADD).** Compute the per-example ratio ρ = ‖D(C(z1,z2)) − D(E(x12))‖ / ‖C(z1,z2) − E(x12)‖. A small ρ alongside a high L_eq means D is absorbing algebra error, being locally non-injective along the error directions. Plot L_comp against L_eq over training.
2. **Calibrate the decoder with a capacity sweep (ADD).**
   - Sweep, for example, width ∈ {16, 32, 64, 128, 256} and depth ∈ {1, 2}.
   - For each, plot L_rec, e_lat(2..4) and e_out(2..4).
   - Choose the smallest D whose L_rec is within about 10% of the best (the knee).
   - Report the main results at two or more capacities to show the conclusions do not depend on this choice.
3. **Probe-decoder test.** Freeze E and C and train a fresh, larger decoder. If e_out(k) improves but e_lat does not change, the small decoder was the bottleneck, not the algebra. Conversely, if e_lat is poor, decoder capacity was never the issue.
4. **Coefficient-ablation test.** Zero the k≥2 coefficients and measure the change in L_rec. If the change is negligible, the model has collapsed onto the affine subalgebra (Q1, 1(e)).
5. **Lipschitz control.** Spectral-normalize D (RAE-style) so that output error ≤ Lip(D)·latent error. This makes e_out an *upper-bounded* proxy for e_lat. The lower bound (bi-Lipschitz) cannot be enforced easily, which is another reason to make the latent metrics primary.
6. **Strongest option (CHANGE, if applicable).** If the inputs x are sampled function values on a grid, use D_analytic(z)(t_j) = Σ_k c_k T_k(t_j). It has zero parameters and the latent *is* the function. Routing-around becomes impossible, and any L_comp error is purely algebraic or truncation error. Keep a small learned D only if x is not a direct function sample (for example, images of plots). Even then, the analytic decoder is a useful auxiliary head.
7. **Too-weak decoders mask differences.** If every composer reaches the same e_out because they all sit at the decoder floor r(k), the comparison carries no information. The re-encode floor in Q3 exposes this.

### Gaps
- I found no study of decoder capacity in equivariant or homomorphic autoencoders specifically. The posterior-collapse evidence concerns stochastic latents with autoregressive decoders, so the analogy to a deterministic AE is only partial.
- Whether an analytic decoder applies depends on what x is in stage A, which the spec summary does not state.

## Q6. Practical experiment hygiene on a single RTX 3050 6 GB laptop GPU: dataset and batch size, runtime, precision, reproducibility

### Takeaway
The model and data are tiny, so neither GPU memory nor compute is the constraint. Numerical precision and reproducibility are. Run C, the losses and all metrics in true FP32 (TF32 off; note that cuDNN's TF32 flag defaults to on). Do not use AMP or bf16 inside C. Run gradcheck in float64. Generate synthetic data on the GPU, and spend the cheap compute on many seeds rather than larger models.

### Cited Findings
- **PyTorch CUDA notes (docs v2.15):**
  - torch.backends.cuda.matmul.allow_tf32 "defaults to False in PyTorch 1.12 and later", while torch.backends.cudnn.allow_tf32 "defaults to True".
  - TF32 works by "rounding input data to have 10 bits of mantissa, and accumulating results with FP32 precision".
  - The newer fp32_precision API takes "ieee" or "tf32", and the old and new settings must not be mixed.
  - "fp16 GEMMs are potentially done with some intermediate reduced precision reductions", and the reduced-precision-reduction switch "is set to True by default for BF16" [V]. — [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html)
- **PyTorch reproducibility notes:**
  - "Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms", and results may differ between CPU and GPU even with identical seeds.
  - torch.use_deterministic_algorithms makes PyTorch prefer deterministic implementations and raises an error for nondeterministic ops that have no deterministic alternative.
  - Use cudnn.benchmark=False.
  - "Use worker_init_fn() and generator to preserve reproducibility" in DataLoaders [V].
  - Deterministic cuBLAS requires CUBLAS_WORKSPACE_CONFIG=:4096:8 (or :16:8) on CUDA ≥ 10.2 [R]. — [PyTorch randomness](https://docs.pytorch.org/docs/2.15/notes/randomness.html)
- **Mixed precision (Micikevicius et al., ICLR 2018):** FP32 master weights, loss scaling and FP32 accumulation are needed to train in FP16 without accuracy loss [R]. — [Mixed precision training](https://arxiv.org/abs/1710.03740)
- **torch.autograd.gradcheck** compares finite-difference with analytic gradients, and the docs recommend double-precision inputs [R]. — [gradcheck docs](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.html)
- **FP64 throughput:** consumer GA10x Ampere parts (RTX 30 series) have FP64 throughput of about 1/64 of FP32, according to a secondary source. NVIDIA's GA102 whitepaper is the primary reference, but the figure was not confirmed from it in this session [V, secondary]. — [Tom's Hardware Ampere deep dive](https://www.tomshardware.com/features/nvidia-ampere-architecture-deep-dive); [NVIDIA GA102 whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf)
- **Chebyshev numerics (Trefethen, *Approximation Theory and Approximation Practice*):**
  - coefficient decay is algebraic for ν-times differentiable functions and geometric for functions analytic in a Bernstein ellipse, and truncation error follows from that decay;
  - interpolant coefficients are *aliased* sums of the true coefficients;
  - Chebyshev evaluation by the three-term recurrence or the Clenshaw algorithm is numerically stable on [−1,1] [R]. — [ATAP](https://people.maths.ox.ac.uk/trefethen/ATAP/)

### Inferences
1. **Memory and data.** For latent [B, C, 9] with C=32 and B=1024, the latent is about 2.9×10⁵ floats (about 1.2 MB). Composition is also small:
   - via Clenshaw/Horner in coefficient space with the product identity T_mT_n = ½(T_{m+n} + T_{|m−n|}), about O(N⁴) ≈ 4k multiply-adds per channel naively;
   - or by evaluating the inner function at ≥ N²+1 = 65 Chebyshev points, applying the outer function with Clenshaw, and transforming back with a DCT.

   Generate triplets on the GPU on the fly, which also sidesteps DataLoader-worker nondeterminism. A fixed 10⁵–10⁶-triplet bank of 128-sample signals is roughly 0.15–1.5 GB in FP32 and fits. Batch sizes of 256–1024 are comfortable.
2. **Runtime (estimate, not measured).** A model with 10⁵–10⁶ parameters run for 1–5×10⁴ steps should take minutes to tens of minutes. Benchmark the first run. At that cost, 10 seeds × about 6 models × a few configurations fits overnight, so **the statistical protocol in Q3 is affordable and should not be cut**.
3. **Precision (derived from format specifications).**
   - FP16 has machine epsilon ≈ 9.8e-4. BF16 has eps ≈ 7.8e-3. TF32 has the same 10-bit mantissa as FP16.
   - Target equivariance errors of about 1e-4 to 1e-6 (relative) are *at or below* that resolution, so AMP or TF32 would corrupt the very quantity being measured.
   - **Run C, L_eq, L_comp and all metrics in FP32 with fp32_precision="ieee"**, or set allow_tf32=False for *both* matmul and cuDNN.
   - If AMP is used at all, use it only for the encoder and decoder trunks, and wrap C in autocast(enabled=False).
   - Use FP64 for unit tests and the oracle floors. The 1/64 FP64 rate does not matter at these tensor sizes.
4. **Truncation semantics.** Define whether C means *truncation of the exact composite* (orthogonal-projection-like) or *interpolation at N+1 points*. They differ because of aliasing (ATAP). Implement the composition exactly up to degree N² and then truncate, and test it against a high-precision reference. Do **not** truncate intermediate products to degree N inside Clenshaw/Horner. The |m−n| term in T_mT_n feeds high-degree content back into low degrees, so early truncation changes even the low-order coefficients of the result (derived from the product identity).
5. **Exact unit tests for C (ADD, derived).** These use T_m∘T_n = T_{mn}:
   - T_2∘T_4 = T_8 must be reproduced exactly;
   - T_3∘T_3 = T_9 truncates to 0 at N=8;
   - C(C(T_2,T_2),T_2) = C(T_2,C(T_2,T_2)) = T_8 exactly (associativity holds where nothing is truncated);
   - add a case where degree overflow makes truncation break associativity, and check the measured defect against a high-precision reference;
   - constants are absorbing and e1 is the identity.

   Run gradcheck and gradgradcheck in float64 on small shapes, using the smoothed L1 norm and points away from any kinks.
6. **Reproducibility checklist.**
   - Seed Python, NumPy and torch.
   - Set torch.use_deterministic_algorithms(True), cudnn.benchmark=False and CUBLAS_WORKSPACE_CONFIG.
   - Record the torch, CUDA and driver versions and a git hash, and save the config and a metrics JSON for every run.
   - Treat bitwise reproducibility as a debugging aid only. Scientific claims come from distributions over seeds (Bouthillier).
   - Laptop thermal throttling changes wall-clock time, not results. Report FLOPs or step counts rather than time in any efficiency claim.

### Gaps
- The RTX 3050 laptop's FP64:FP32 ratio was not confirmed from an NVIDIA primary source. It is immaterial at these sizes.
- Runtime figures are estimates. No benchmark was run in this session.
- I found no published study of FP16/BF16 error accumulation in *learned* Chebyshev composition specifically. The precision recommendation rests on format resolution against target error magnitudes.
