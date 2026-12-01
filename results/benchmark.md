# Measured benchmark

The subsequent trained conditional generative model has its own [measured report](conditional-generation.md), with direct posterior sampling, held-out coverage diagnostics and an independent numerical comparison. The operator/PINN study below is retained unchanged as the original experiment.

This report describes a completed local CPU run, not illustrative output. Exact configuration, package versions, seed, training timings and data hash are in [metrics.json](metrics.json). Numeric fields, posterior masses, design responses and optimizer histories are included alongside this report.

96 training cases; 12 validation, 24 test and 24 OOD cases. All data is synthetic and dimensionless. Seed 42. The learned operator contains **14,209 parameters**. Training labels use a 33×21 grid; evaluation uses a 65×41 grid. Both operator continuations receive 2,000 optimizer steps from the same 1,500-step initialization.

![Full experiment overview](../figures/overview.png)

## Forward operator: useful improvement, limited extrapolation

| Metric | Data only | Physics informed |
|---|---:|---:|
| Test mean relative field L2 error | 2.598% | **2.462%** |
| Test 90th-percentile relative error | 3.889% | **3.747%** |
| Test absolute field RMSE | 0.01335 | **0.01276** |
| Test PDE residual RMS | 0.1394 | **0.0996** |
| OOD mean relative field L2 error | **4.559%** | 4.617% |
| OOD PDE residual RMS | 0.1770 | **0.1697** |

The physics penalty reduces in-distribution PDE residual by about 28.5%, with a modest field-error improvement. It does **not** improve mean relative field error on the unseen lower-diffusivity range. Lower residual alone is therefore insufficient evidence for better extrapolation.

The 65-versus-129-node reference refinement discrepancy on one held-out case is `6.65e-5` relative L2. This is much smaller than neural field error, but it checks only one case and does not certify the full parameter domain.

Measured warmed single-case forward time is about 0.91 ms for the operator and 11.22 ms for the numerical solver on the same 65×41 output grid. Loading, training, numerical anchor solves, posterior evaluation and inverse design are excluded. These timings do not establish a complete workflow speedup.

## Sparse inverse PINN

The PINN uses 20 noisy values at four positions and five times, a known source and no full-field training labels. Parameters are initialized at the prior midpoint. Independent Gaussian observation noise has standard deviation 0.01.

| Unknown | Generating value | PINN estimate | Relative error |
|---|---:|---:|---:|
| Diffusivity D | 0.070000 | 0.069922 | **0.111%** |
| Cubic reaction k | 1.800000 | 1.808692 | **0.483%** |

This is one successful synthetic inverse problem. It is not an uncertainty interval or evidence of recovery across arbitrary source/measurement configurations. The separate numerical posterior has a different mean because it integrates parameter uncertainty conditioned on the particular noise realization; the PINN objective is a regularized point estimate.

## Bayesian inverse: forward accuracy is not enough

| Likelihood model | Posterior mean D | Posterior mean k | Total variation from numerical posterior |
|---|---:|---:|---:|
| Numerical reference | 0.075656 | 1.725023 | 0 |
| Raw operator | 0.085028 | 1.628666 | **0.7907** |
| Validation-error inflation | 0.083139 | 1.659762 | 0.7417 |
| Operator + 81 numerical anchors | **0.075654** | **1.725067** | **0.00158** |

The raw operator posterior is substantially distorted even with a 2.46% average forward-field error. A scalar variance inflation does little to repair correlated, parameter-dependent bias.

The anchor correction fits a vector observation discrepancy on **81 preselected parameter points**, using no other reference outputs for fitting. Its non-anchor observation-prediction RMSE is `6.95e-4`, below the 0.01 observation noise. The close posterior match demonstrates that a small numerical calibration layer helps on this smooth two-parameter example. This is not evidence that an uncorrected neural likelihood is trustworthy.

The full 41×41 numerical posterior requires 1,681 solves for this benchmark. Those solves are retained for validation; we do not present that total computation as an 81-solve end-to-end run. The anchor correction would require 81 physical-model evaluations for this fixed known source and observation layout. Its accuracy has not been tested over repeated experiments or high-dimensional parameter spaces.

The nested 21×21-versus-41×41 numerical-posterior mean shifts are about `0.00019` in D and `−0.00592` in k. The 41×41 reference is a numerical quadrature approximation, not an exact posterior certificate.

## Inverse source design

The target is generated independently on a 129-node grid. Three bounded source coefficients are optimized using the learned operator and autograd, then replayed with that finer solver.

| Response error at target sensors | RMSE |
|---|---:|
| Initial source, numerical solver | 0.18040 |
| Optimized source, surrogate prediction | 0.01016 |
| Optimized source, independent numerical replay | **0.00849** |

The independently verified RMSE decreases by about **95.3%** relative to the initial source. The designed coefficients `[2.1236, 0.2840, −0.1972]` differ from the generating coefficients `[2.2, 0.25, −0.1]`: this experiment targets response matching, not unique recovery of source coefficients. L-BFGS-B reports convergence; global optimality is not established.

## Practical interpretation

The project demonstrates an end-to-end method chain with explicit numerical checks. Its strongest result is not a single neural metric: the same workflow exposes an unreliable raw posterior, tests a corrective numerical layer and independently verifies the final design. Real-device calibration, arbitrary-function operator generalization, repeated-experiment uncertainty coverage and paper-level multi-seed studies remain future work.
