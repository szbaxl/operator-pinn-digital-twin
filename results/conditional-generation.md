# Measured conditional generative posterior experiment

This report covers an actual trained **Conditional RealNVP** posterior estimator. Exact settings and numerical results are in [conditional/metrics.json](conditional/metrics.json); weights, simulation data, posterior samples, coverage arrays and training history are included in the repository.

![Conditional posterior learning, sampling and verification](../figures/conditional_posterior.png)

## What was trained

A 125,196-parameter conditional normalizing flow learns `q(D,k | observations,known_source,known_noise)`. Six invertible affine-coupling layers transform independent Gaussian latent draws into bounded physical parameter samples. The supported condition is 20 measurements at fixed locations/times, three source coefficients and a known noise scale.

Training used 6,000 new numerical PDE cases, with 600 independent validation cases and 128 separate prior-predictive evaluation cases. Gaussian noise is freshly augmented during training. Validation selected step 7,300 of 8,000 optimizer steps. No sample or density from the main-case numerical posterior was used as a training label, and no reference-grid value selected the checkpoint.

## Main-case numerical posterior comparison

The flow is conditioned on the original 20 noisy measurements, known source `[2.1,0.15,−0.12]`, and known observation-noise standard deviation 0.01. It generates **10,000 samples directly**, without a new PDE solve, optimization run or posterior-grid sampling step.

| Quantity | Conditional flow samples | Numerical grid reference |
|---|---:|---:|
| Posterior mean D | 0.076138 | 0.075656 |
| Posterior mean k | 1.717466 | 1.725023 |
| 95% interval D | [0.06460, 0.08821] | [0.06295, 0.08558] |
| 95% interval k | [1.49367, 1.94290] | [1.47659, 1.90151] |

The normalized density's total variation distance on the 41×41 reference grid is **0.05477**. The integral of the *unnormalized continuous flow density* on that grid is **1.00008**, helping check that normalization has not hidden gross grid under-resolution. Discretized reference intervals and Monte Carlo sample intervals are numerically different estimators; neither is an exact coverage certificate.

For context, the original raw DeepONet likelihood had total variation distance 0.7907, and its 81-anchor numerical correction achieved 0.00158. These are different inference routes and budgets. The conditional generator has a larger offline simulation investment and no per-query anchor solves; it does not outperform the anchor-corrected likelihood on this one case.

## Held-out prior-predictive diagnostics

Each of 128 separate simulator cases uses a new physical parameter/source combination, noise scale in `[0.01,0.03]` and fresh measurement noise. The flow draws 1,024 posterior samples per case. This set is evaluation-only; it does not fit an interval calibration rule.

| Nominal central marginal interval | Empirical D coverage | Empirical k coverage |
|---|---:|---:|
| 50% | 54.7% | 53.9% |
| 80% | 80.5% | 83.6% |
| 90% | 89.8% | 94.5% |
| 95% | **93.0%** | **96.9%** |

Mean posterior truth ranks are 0.537 for D and 0.459 for k. Marginal rank histograms are included below. These finite-sample diagnostics show remaining bias/dispersion errors and do not prove calibration across arbitrary conditions, real experiments, altered priors or new sensor geometries.

![Prior-predictive rank diagnostics](../figures/conditional_ranks.png)

## Independent physical replay and computation

64 generated main-case parameter draws are independently evaluated with the **129-node PDE solver**. The posterior mean latent-response RMSE against noisy measurements is **0.00837**. The figure's band describes latent response variation across draws; it excludes new measurement noise.

Measured local offline costs were about 70.5 seconds for 6,728 simulations and 50.4 seconds for flow optimization, excluding other evaluation and startup overhead. Warm generation of 10,000 samples took about **25.6 ms**, including array conversion but excluding model loading, condition construction and physical replay. These hardware-specific measurements are not an end-to-end acceleration claim.

## Current boundary

The implementation is conditional generative posterior estimation with a normalizing flow. It does not implement diffusion, arbitrary sensor sets, unknown observation noise, high-dimensional geometry inference or a new PDE-residual learning loss. All data is synthetic, the inverse target has two dimensions, and reported results use one training seed. The independent numerical reference remains important when assessing a learned posterior.
