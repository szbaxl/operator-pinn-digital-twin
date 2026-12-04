# Measured deterministic inverse prediction

This extension adds a non-Bayesian measurement-to-parameter predictor and a standalone per-case inverse PINN command. Both were run on actual saved synthetic measurements. See [inverse-operator metrics](deterministic_inverse/metrics.json), [standalone PINN metrics](deterministic_inverse/pinn_cli.json) and [methods](../docs/deterministic-inverse.md).

![Deterministic inverse prediction and independent replay](../figures/deterministic_inverse.png)

## Trained point inverse operator

The model contains 26,115 parameters: an observation-to-parameter encoder plus a differentiable forward DeepONet decoder. Training uses 6,000 synthetic parameter/observation pairs, 600 validation cases, a 3,000-step encoder warm-up and two matched 2,500-step joint continuations. Evaluation uses 128 held-out simulation cases with independent observation noise in the declared `[0.01,0.03]` range.

The comparison controls for shared initialization, supervised minibatches and step counts. Both branches inherit the same physics-pretrained forward decoder. “No extra PDE” below means no additional PDE residual in joint continuation, rather than a fully physics-free baseline. Neither branch uses a posterior distribution, generative samples or Bayesian optimization/inference.

| Held-out metric | No extra PDE continuation | PDE-regularized continuation |
|---|---:|---:|
| D RMSE | 0.009334 | 0.009331 |
| k RMSE | 0.26290 | 0.26288 |
| Mean absolute relative D error | 8.952% | 8.950% |
| Mean absolute relative k error | 19.279% | 19.285% |
| PDE residual RMS | 0.09903 | **0.09033** |
| Neural observation-fit RMSE | 0.02198 | 0.02197 |

The PDE term lowers residual RMS by about **8.8%**, while parameter errors remain essentially unchanged. The current training does not establish a parameter-accuracy benefit from PDE regularization. Synthetic labels are explicitly used in offline inverse-operator training; the experiment is not label-free.

The separate 32-case lower-diffusivity test lies outside the encoder's permitted output range. Its true `D ∈ [0.012,0.027]` cannot be represented by an output constrained to `[0.03,0.18]`. The PDE-regularized model's mean relative D error is about **113%** there. This is a support-limit negative control, not evidence of useful out-of-domain inversion. A practical application must revisit the admissible range and identifiability before using that model on new regimes.

## Standalone deterministic routes on the original case

The shared file [observations.npz](observations.npz) contains coordinates and noisy measured values only. Known source is `[2.1,0.15,−0.12]`; generating values `(0.07,1.8)` are used only to score the estimates below.

| Quantity | Direct inverse operator | Per-case inverse PINN |
|---|---:|---:|
| Estimated D | 0.077703 | 0.069922 |
| Estimated k | 1.717884 | 1.808692 |
| Relative D error on this case | 11.005% | 0.111% |
| Relative k error on this case | 4.562% | 0.483% |
| Neural observation-fit RMSE | 0.01256 | 0.00365 |
| Independent numerical replay RMSE | **0.00870** | **0.00879** |

The PINN starts from the physical midpoint, receives only measured values and the PDE, and optimizes for 3,000 steps. It does not receive the trained inverse operator, generating parameters or parameter labels. Its successful recovery here is a single-case result, not a held-out population accuracy claim.

Both estimates explain the noisy observations similarly when independently replayed, despite differing parameter errors. This illustrates the parameter trade-offs in the inverse problem and the importance of evaluating parameters and observation consistency separately. A low fitting residual is not a certificate of unique parameter identification.

Warm direct parameter prediction averaged approximately **0.039 ms** on the local CPU, excluding startup, loading, field decoding and numerical replay. The standalone PINN command took about **11.0 seconds** for fitting and field export preparation, excluding numerical replay and output-file writing. These measure different scopes; they are not an equal-work speed benchmark.

## Delivered interfaces

```bash
python -m opentwin.solve_inverse --method operator --observations results/observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --verify --output outputs/operator_inverse.npz
python -m opentwin.solve_inverse --method pinn --observations results/observations.npz --source 2.1 0.15 -0.12 --steps 3000 --verify --output outputs/pinn_inverse.npz
```

Both produce point parameters, reconstructed fields and diagnostics. Optional `--verify` invokes a finer numerical solver. The operator has a fixed observation-layout contract; the PINN can optimize against other point layouts in the same domain. Neither output is a posterior sample or calibrated interval.

All data is synthetic and the PDE is a dimensionless transport-reaction testbed. Real-device calibration, multiple training seeds, label-free amortized inversion and robust generalization across regimes remain future work.
