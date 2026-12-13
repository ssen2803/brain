# brain: algebraic latent spaces, one gated stage at a time

[עברית](README.he.md)

## The long-term goal

The project starts from a thesis about where AI falls short of the brain: dynamic process management, efficient latent representation of different mathematical objects, and short- and long-term memory. The target architecture is one computational pipeline built from three sub-assemblies, each answering one of those gaps:

1. **Sub-assembly 1: decomposing phenomena into representation series in a central latent space.** A phenomenon or a transformation is mapped to a structured representation in which operating on it becomes algebra. The current candidate is a Chebyshev monoid for non-invertible operators: a map is stored as its Chebyshev coefficients, and composing two maps becomes a fixed, exact operation on those coefficients.
2. **Sub-assembly 2: dynamic, geometry-adapted allocation.** Takes the structural insight that sub-assembly 1 produced and uses it to allocate neurons to a network whose geometry fits the problem.
3. **Sub-assembly 3: declared, weighted graph memory.** Links phenomena and conclusions as an explicit graph, with weights and declared inference paths, so that memory is efficient, auditable and aims at reliability.

Everything in this repository so far belongs to **sub-assembly 1**. The question running through it is whether a learned encoder can map objects into a latent space where composition is a fixed algebraic operation, and whether that structure generalises to chains longer than anything seen in training.

## How the work is run

- **Waterfall for direction, short sprints for execution.** Every stage is tied to the final architecture before it starts.
- **Pre-registered gates.** Each stage's spec and pass criteria are committed in [`docs/specs/`](docs/specs/) before the runs that test them. A failed criterion counts as failed; nothing is relaxed after the fact.
- **Stop after every report.** No stage moves on until the results have been reviewed.
- **Strict determinism.** FP32 IEEE, no TF32, deterministic CUDA algorithms. Training is reproducible per seed on the same hardware.

Reports in `results/` are in Hebrew; figure labels are in English.

## Status

| Stage | Question | Outcome | Where |
|---|---|---|---|
| A (sprints 0–4) | Does a Chebyshev latent with a frozen composition engine beat other latent algebras on long chains of 1D maps? | Beats a 3×3 matrix latent ~10× at `k = 3, 4` on 10/10 seeds. But part of the gain came from smoothing the high degrees | Tag `stage-a-course-final` |
| 1A | Can the latent be faithful to the true spectrum, folding maps included, instead of smoothing it? | First attempt failed its gate. The fix, 1a-v2, passed all 14 criteria on 5/5 seeds | Tag `stage-1a-final` (this release) |
| 1B | Does the same algebra work on 2D image warps, supervised from pixels only, with no anchors? | In progress, not yet published | — |

## Stage 1A: spectral fidelity

### Why

Stage A's final Chebyshev model (`c5`) closed the sub-interval retract found in sprint 3b, but it paid for it with spectral shrinkage. The scale of the latent was off (`|a| = 1.14`). The spread of coefficients 5–8 fell to 0.10–0.28 of the truth. Folding (non-monotone) maps were flattened, at a distance of 0.349 from their projection, against 0.001–0.008 for monotone maps. And at `k = 4` the model was 24× above the oracle floor.

### What was tried

Stage 1A keeps the Stage A model, data, test set and hyperparameters (`N = 8`, the 37-node engine, the learned decoder), so it compares directly with `c5` and Latent-MLP. It changes only the losses:

- **Two anchors fix the gauge.** A learned decoder leaves a free conjugation `f ↦ a·f(y/a) + c`. The linear map `0.85·t` alone is blind to stretching. Adding a cubic `0.85·t − 0.25·t³` pins `|a|` and the shift, leaving only `±id`.
- **The first attempt (1A)** removed the coefficient penalty `L_reg` and tested two models on 2 seeds. M1 added the anchors and a composition-tail penalty `L_tail`. M2 also added an H1 (derivative) term on reconstruction. The gate failed. M1 passed 12 of 14 criteria. M2 passed all 14 on seed 0, but seed 1 never converged (`|a| = 0.765`, 64% of steps clipped). `L_tail` turned out to be inert.
- **The fix (1a-v2)** removed `L_tail` and added a high-degree penalty `L_hp = Σ_{k=6..8} k² z_k²` (`λ_hp = 0.01`, chosen by a mini-HPO). It also raised the anchor weight to `λ_id = 3` and ramped the H1 term in over steps 1,000–3,000 instead of applying it at full weight from step 0.

### Result

Gate 1a-v2 required all 14 criteria (calibration, no flattening, generalisation and stability) on 5 of 5 seeds. It passed on all of them, and no threshold was relaxed. The tightest margin was folding-map extremum preservation, at 0.962–0.969 against 0.95.

Median output error `e_out` on Stage A's test set (2,000 chains), median over 5 seeds:

| `k` | 1a-v2 | Better than `c5` by | Better than Latent-MLP by | ÷ oracle |
|---|---|---|---|---|
| 1 | 6.7e-5 | ×8.9 | ×0.73 (Latent-MLP is better) | – |
| 2 | 1.5e-4 | ×11 | ×3.1 | 70 |
| 4 | 7.9e-4 | ×14 | ×19 | 1.77 |
| 6 | 3.5e-3 | ×9.0 | ×23 | 1.12 |

![Stage 1a-v2 output error by family](results/stage_1a_v2/e_out_by_family_v2.png)

- **The crossover from Stage A is gone.** In sprint 4, Latent-MLP beat Chebyshev at `k = 2, 3`. Here 1a-v2 wins from `k = 2` on.
- **Chains with a folding map sit near the oracle floor:** 1.76e-3 against 1.44e-3 at `k = 4`. The remaining gap is in monotone chains (21× the oracle at `k = 4`), which is the encoder/decoder floor, not truncation.
- **The latent is calibrated:** `|a|` is 0.987–0.991 on every seed, and the linear R² to the true coefficients is 0.9999.

### What the result does not show

- **The contribution of `L_hp` was not isolated.** There was no `λ_hp = 0` arm, and the chosen value sits at the edge of its grid.
- **Single-map reconstruction is still worse than Latent-MLP's** by about 27%.
- **The anchors are supervision on two known maps.** They fix the gauge, but they are not available in every setting. Stage 1B removes them.

Full reports: [`results/stage_1a/stage_1a_report.md`](results/stage_1a/stage_1a_report.md) (the failed first attempt) and [`results/stage_1a_v2/stage_1a_v2_report.md`](results/stage_1a_v2/stage_1a_v2_report.md) (the passing recipe). Specs: [`docs/specs/2026-12-08-stage-1a-spectral-fidelity.md`](docs/specs/2026-12-08-stage-1a-spectral-fidelity.md) and [`docs/specs/2026-12-08-stage-1a-v2.md`](docs/specs/2026-12-08-stage-1a-v2.md).

## Stage A: a homomorphic autoencoder with a Chebyshev latent

Stage A asks whether an autoencoder can learn a latent space in which composing two functions becomes a fixed algebraic operation. The encoder maps a function `f: [-1, 1] → [-1, 1]`, sampled at 64 points, to 9 Chebyshev coefficients (degree `N = 8`). Composition is not learned: a frozen, differentiable engine samples at 37 Chebyshev nodes and returns the exact degree-8 projection `P_8(f∘g)`. A learned decoder maps the coefficients back to 64 samples.

The test is how well a chain of `k` composed maps decodes when the model trained only on single maps and pairs (`k ≤ 2`). Sprint 4 compares this Chebyshev latent with three other latent algebras under the same encoder, decoder and parameter budget.

Stage A was a course project limited to sprints 0–4 and is closed at the tag `stage-a-course-final`.

### Main result

Sprint 4 trained 4 models × 10 paired seeds (the same encoder and decoder initialisation for every model within a seed) for 30,000 steps each, and tested them on 2,000 chains up to `k = 6`. The primary metric is the median output error `e_out(k)`: the mean squared error of the decoded composite over the 64 points, normalised so that 0 is perfect and 1 equals predicting the mean.

The pre-registered decision gate compared Chebyshev with a 3×3 matrix latent, whose composition is matrix multiplication, at `k = 3` and `k = 4`. Chebyshev won at both, with a lower error on all 10 seeds:

| Rival latent | k = 2 | k = 3 | k = 4 | k = 6 |
|---|---|---|---|---|
| Matrix 3×3 (`M_outer @ M_inner`) | 5.0× | **9.5×** | **10.7×** | 11.2× |
| Latent-MLP (learned composer, 18→64→64→9) | 0.29× | 0.79× | 1.42× | 2.41× |
| Additive (`z_outer + z_inner`) | 11.2× | 14.6× | 16.6× | 17.8× |

Each cell is the median paired ratio of the rival's error to Chebyshev's, so a value above 1 means Chebyshev is better. Every comparison is significant at a Holm-corrected p = 0.0234 (Wilcoxon, 12 tests), which is the smallest value possible with 10 seeds and 12 tests. The full tables, with 95% confidence intervals, are in [`results/sprint4/sprint4_report.md`](results/sprint4/sprint4_report.md).

Against the learned composer there is a crossover. Latent-MLP is 3.4× better inside the training distribution (`k = 2`) and still slightly better at `k = 3`, while Chebyshev pulls ahead at `k = 4` and `k = 6`. The likeliest reason is associativity: at `k = 4`, the spread between different bracketings of the same chain is 5.6e-7 for Chebyshev and 4.8e-2 for Latent-MLP.

### What the result does not show

- **The low bracket spread comes from smoothing, not from exact representation.** A read-only diagnosis of the 10 Chebyshev checkpoints found that the latent shrinks high-degree coefficients: energy at degree ≥ 2 is 0.152, against 0.200 for the true projection. Its bracket spread is about 200× *below* that of the true projection `P_8`. In the seed-0 examples, monotone maps decode almost exactly and a folding map is flattened. See [`results/sprint4/retract_posthoc.md`](results/sprint4/retract_posthoc.md). Stage 1A was built to fix this.
- **Chebyshev is far from its own floor.** At `k = 4` its error is 24× above the oracle (1.09e-2 against 4.5e-4), and its single-map reconstruction is worse than that of Matrix and Latent-MLP.
- **The hyperparameter search hit the edges of its grid.** All three rivals chose the highest learning rate, and Chebyshev chose the highest regularisation weight. Gradient clipping at 1.0 was active in 99% of Additive's steps and in a median 45% of Matrix's.

### How Stage A got here

| Stage | Question | Outcome |
|---|---|---|
| Sprints 1–2 | Build the composition engine, the FP64 references and a stratified generator of 1D maps | Tested, including an FP64 gradcheck of the engine |
| Gate 1 | Does composing exact degree-8 projections through the engine stay close to the true composite? | Passed: median `t(4)` = 3.4e-6, against a threshold of 1e-3 |
| 3a | Sanity run: learned encoder with a fixed analytic decoder | No gate; set up the metrics used in later sprints |
| 3b | Replace the analytic decoder with a learned one | Gate failed on 3 of 9 criteria. Diagnosis: the latent encoded each map on a sub-interval of [-1, 1] (a retract, with a scale of 0.58 and 0.69 on the two seeds) |
| 3b-v2 | Fix with spectral conditioning, a variance floor and a `λ_reg` sweep | Gate failed on one criterion group: the spread of high-degree coefficients reached 13× that of the truth, and the bracket spread did not fall enough. Accepted as the base for sprint 4 |
| Sprint 4 | Chebyshev against three other latent algebras, 10 paired seeds | Chebyshev beats Matrix 3×3 (see above) |
| Post-hoc | Is the 3b retract still there in sprint 4? | Gone on all 10 seeds, replaced by spectral shrinkage |

## Environment and determinism

| | Gate 1, 3a, 3b, 3b-v2 | Sprint 4, post-hoc diagnosis, Stage 1A, final tests |
|---|---|---|
| Hardware | CPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU, CUDA 12.8 |
| Python | 3.14.7 | 3.12.10 |
| torch | 2.14.0+cpu | 2.11.0+cu128 |
| numpy | 2.5.2 | 2.5.4 |
| Other | matplotlib 3.11.1, pytest 8.4.2 | matplotlib 3.11.2, scipy 1.18.1, pytest 9.2.0 |

There is no lock file; the versions above are the ones the results were produced with.

`stage_a.set_precision_policy()` sets one precision policy for every run:

- FP32 IEEE in all models, with no autocast, bf16 or fp16. The diagnostic fits run in FP64.
- `torch.backends.cuda.matmul.allow_tf32 = False` and `torch.backends.cudnn.allow_tf32 = False`.
- `torch.set_float32_matmul_precision("highest")`.
- `cudnn.benchmark = False`, `cudnn.deterministic = True`, `torch.use_deterministic_algorithms(True)`.
- `CUBLAS_WORKSPACE_CONFIG=:4096:8`, set when `stage_a` is imported.

`stage_a.precision_report()` returns the state actually in effect, and every results JSON stores it next to the commit hash. Training is deterministic per seed on the same hardware. Sprint 4 (GPU) is not bit-identical to 3b-v2 (CPU).

## Reproducing the results

Run every command from the repository root, with two interpreters matching the table above:

```powershell
$CPU  = "path\to\cpu\python.exe"    # torch 2.14.0+cpu
$CUDA = "path\to\cuda\python.exe"   # torch 2.11.0+cu128
```

| Step | Command | Approx. time |
|---|---|---|
| Tests (103) | `& $CUDA -m pytest stage_a/tests` | ~1 min |
| Gate 1: oracle floor | `& $CPU -m stage_a.oracle_eval --out results/gate1` | ~1 min |
| Sprint 3a: analytic decoder | `& $CPU -m stage_a.train_sanity --out results/sanity_3a` | ~5 min |
| Sprint 3b: learned decoder | `& $CPU -m stage_a.train_sanity_3b --out results/sanity_3b` | ~17 min |
| 3b retract diagnosis | `& $CPU -m stage_a.diag_latent --regen` (regenerates and saves the 3b weights), then `& $CPU -m stage_a.diag_latent` | |
| Sprint 3b-v2 | `& $CPU -m stage_a.train_sanity_3b_v2 --out results/sanity_3b_v2` | ~42 min |
| Sprint 4: HPO | `& $CUDA -m stage_a.sprint4 hpo --out results/sprint4 --workers 10` (also writes `docs/specs/sprint4_hpo_frozen.md`) | hours |
| Sprint 4: main run | `& $CUDA -m stage_a.sprint4 main --out results/sprint4 --workers 10` | hours |
| Sprint 4: probes | `& $CUDA -m stage_a.sprint4 probes --out results/sprint4 --workers 8` | |
| Sprint 4: evaluation and report | `& $CUDA -m stage_a.eval_sprint4 --out results/sprint4` | ~2 min |
| Post-hoc retract diagnosis | `& $CUDA -m stage_a.retract_posthoc` | ~2 min |
| Stage 1A (first attempt) | `& $CUDA -m stage_a.train_stage1a prepare`, then `hpo1`, `hpo2`, `main`; then `& $CUDA -m stage_a.eval_stage1a` | hours |
| Stage 1a-v2 | `& $CUDA -m stage_a.train_stage1a_v2 prepare`, then `hpo`, `main`; then `& $CUDA -m stage_a.eval_stage1a_v2` | hours |

Sprint 4 runs are separate processes that each write a `done.json`, so they can be stopped and resumed. `SPRINT4_SMOKE=1` runs a shortened version to check the pipeline. The post-hoc diagnosis only reads the sprint 4 checkpoints and does not train. Stage 1A reuses the sprint 4 data and compares against the sprint 4 checkpoints, so sprint 4 has to be run first. Checkpoints (`*.pt`), cached data (`*.npz`) and run logs are not in git, since the commands above regenerate them.

## Outputs

| Stage | Report | Figures |
|---|---|---|
| Gate 1 | `results/gate1/gate1_report.md` | `t_vs_k_by_N.png`, `exit_rates.png`, `lipschitz_hist.png` |
| 3a | `results/sanity_3a/sanity_report.md` | `train_curves.png`, `grad_stability.png` |
| 3b | `results/sanity_3b/sanity_3b_report.md`, `results/sanity_3b/latent_functions_diag.md` | `train_curves.png`, `grad_stability.png`, `latent_vs_truth.png`, `latent_functions_diag.png` |
| 3b-v2 | `results/sanity_3b_v2/sanity_3b_v2_report.md` | `train_curves.png`, `grad_stability.png`, `latent_vs_truth.png`, `latent_functions_diag.png` |
| Sprint 4 | `results/sprint4/sprint4_report.md` | `e_out_by_k.png`, `paired_ratios.png`, `reencode_ratio.png`, `retrieval.png`, `val_curves.png` |
| Post-hoc | `results/sprint4/retract_posthoc.md` | `latent_functions_c5.png` |
| Stage 1A | `results/stage_1a/stage_1a_report.md` | `e_out_by_family.png`, `latent_functions_stage1a.png` |
| Stage 1a-v2 | `results/stage_1a_v2/stage_1a_v2_report.md` | `e_out_by_family_v2.png`, `latent_functions_v2.png` |

Figures sit in the same folder as their report. Each report also has a full JSON next to it (`gate1.json`, `sanity.json`, `sanity_3b.json`, `sanity_3b_v2.json`, `sprint4.json`, `retract_posthoc.json`, `stage_1a.json`, `stage_1a_v2.json`). The HPO choices are in `results/sprint4/hpo/hpo_selection.json`, `results/stage_1a/hpo{1,2}_selection.json` and `results/stage_1a_v2/hpo_selection.json`, and the mapping from seeds to checkpoints is in each stage's `main_manifest.json`.

## Code layout

- `stage_a/data_gen.py`: the map families and the chains.
- `stage_a/cheb_engine.py`: the composition engine.
- `stage_a/models.py`, `stage_a/baselines.py`: the models, including the four latent algebras of sprint 4.
- `stage_a/train_sanity*.py`, `stage_a/sprint4.py`: training for Stage A.
- `stage_a/losses_1a.py`, `stage_a/labels_1a.py`, `stage_a/metrics_type.py`: Stage 1A losses (anchors, tail, H1, `L_hp`), family labels and the type-preservation metric.
- `stage_a/train_stage1a.py`, `stage_a/train_stage1a_v2.py`: Stage 1A training.
- `stage_a/oracle_eval.py`, `stage_a/sanity_eval*.py`, `stage_a/eval_sprint4.py`, `stage_a/eval_stage1a*.py`: evaluation and reports.
- `stage_a/diag_latent.py`, `stage_a/retract_posthoc.py`: latent diagnosis.
- `stage_a/tests/`: the test suite.

## License

MIT. See [`LICENSE`](LICENSE).
