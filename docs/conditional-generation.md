# Conditional generative inference of physical parameters

The project now includes a trained **conditional RealNVP normalizing flow**. Given sparse measurements and known experimental conditions, it transforms fresh Gaussian noise into samples of the physical-parameter posterior. It is an actual learned conditional density model, separate from the earlier quadrature and numerical-anchor correction.

```text
20 noisy measurements + known source coefficients + known noise scale
                          ↓
                 conditional encoder
                          ↓
Gaussian latent noise → invertible conditional flow → bounded samples of (D,k)
```

## Input contract

The model conditions on 24 numbers: 20 measured field values, three known source coefficients `(a0,a1,a2)`, and `log(sigma)`. The sensor geometry is fixed: spatial coordinates `[0.2,0.4,0.6,0.8]` at times `[0.15,0.3,0.5,0.75,1.0]`, in time-major order. Its coordinates are saved in the checkpoint and checked by the sampling CLI. This first model does not accept arbitrary sensor positions, missing measurements or variable observation counts.

Known source bounds match the original PDE study. Known independent Gaussian noise standard deviation lies in `[0.01,0.03]`; noise scale is an input, not inferred. Only `D,k` are generated. Source coefficients are known conditions, not hidden targets.

## Conditional density architecture

The condition encoder has two width-96 SiLU layers. Six alternating affine coupling layers transform the two-dimensional parameter representation, each using a width-96 two-hidden-layer conditioner. Log scales are bounded by a tanh transform for stable optimization. Coupling networks are identity-initialized, and both forward/inverse transformations have analytic log determinants.

Physical parameters are mapped from their bounded intervals into unconstrained logit coordinates. The learned flow maps those coordinates to a standard Gaussian. Training maximizes the exact model density in **physical parameter coordinates**, including both coupling and bounded-transform Jacobians. Sampling reverses the transforms. A tiny `1e-7` unit-interval clamp prevents floating-point samples from landing exactly on parameter bounds; this is a numerical approximation at the support boundary.

The model contains 125,196 trainable parameters. It can represent correlated conditional distributions; this experiment does not establish recovery of multimodal posteriors. An exact density for the learned model is not the exact physical posterior.

## Simulation-based training

Training uses **6,000 independently generated numerical PDE parameter/source cases**, 600 validation cases and 128 separate prior-predictive evaluation cases. Each case has fresh parameters drawn by independent seeded Latin-hypercube designs over the declared bounded prior. Numerical observations use 65 spatial nodes and exact requested observation times. Noise scales are sampled log-uniformly; fresh Gaussian observation noise is added during each training step.

The target pair is the generating `(D,k)`. No posterior-grid samples, main-case posterior densities, numerical correction anchors or DeepONet outputs enter training. This is prior-predictive neural posterior estimation: learn `q_phi(D,k | y,known_conditions)` by minimizing negative conditional log likelihood on simulator-generated pairs. It is conditioned on physical simulations, but its objective does not include a new PDE-residual penalty.

Feature standardization is fitted on training conditions only. Validation uses a fixed independent noisy set and chooses the checkpoint. Optimization runs 8,000 steps with batch size 256, Adam, cosine-decayed learning rate from `5e-4` to `5e-5`, gradient clipping, and seed 20261202. The best validation checkpoint in the measured run is step 7,300. The 128-case coverage set never selects or calibrates the model weights.

## Evaluation

- **Main-case density comparison:** evaluate the flow density on the existing 41×41 physical parameter grid, including trapezoidal weights, and compare with the independently computed numerical posterior. Also report the grid's integral of the continuous flow density to detect gross quadrature under-resolution.
- **Generative samples:** draw 10,000 samples from fresh Gaussian noise, calculate sample means/intervals, and plot the joint/marginal distributions.
- **Prior-predictive diagnostics:** on 128 unseen parameter/source/noise cases, draw 1,024 samples each and measure 50/80/90/95% marginal interval coverage and truth ranks. These small-sample diagnostics are not a coverage guarantee or a comprehensive simulation-based calibration study.
- **Physical replay:** independently evaluate 64 generated main-case parameter draws with a 129-node PDE solver. The plot shows latent response intervals; it does not add observation noise to produce noisy predictive intervals.

The main case is a synthetic inverse problem already present in the repository. Matching it does not demonstrate generalization to real experimental data or arbitrary observation layouts. Generating a new posterior needs no solver calls after offline training, but creating the training corpus required 6,728 numerical simulations. The original reference grid and 64 predictive replays add evaluation costs. No end-to-end computation saving is claimed for the one-case benchmark.

## Run the trained generator

```bash
python -m opentwin.sample_posterior \
  --checkpoint artifacts/conditional_flow.pt \
  --observations results/posterior.npz \
  --source 2.1 0.15 -0.12 --sigma 0.01 \
  --samples 10000 --output outputs/generated_posterior.npz
```

On PowerShell, put the command on one line rather than using Bash continuation backslashes. The observation file must contain `coordinates[20,2]` and `measurements[20]` in the fixed layout. Output includes generated `samples[count,2]` and the known conditions. Input checks reject a different geometry, nonfinite observations and known conditions outside the trained domain.

To reproduce training and evaluation:

```bash
python -m opentwin.train_posterior --output outputs/conditional
```

The initial run generates simulations. Later runs reuse the same cached arrays only when size/seed settings match; otherwise choose a new output directory. The simulation archive is included under `results/conditional/` for provenance and independent analysis, along with measured metrics, sample/rank arrays and training history. The trained weights are under `artifacts/`.

## What remains

This implements conditional normalizing-flow posterior generation. Conditional diffusion is still not implemented. Remaining research includes variable-geometry set encoders, unknown/correlated noise, out-of-domain diagnostics, repeated fixed-condition coverage studies, more physical unknowns and comparisons with additional density architectures. The model requires retraining if its prior/domain or observation contract changes substantially.

## Primary method references

- [Real NVP](https://arxiv.org/abs/1605.08803): invertible affine coupling and exact learned densities.
- [Benchmarking simulation-based inference](https://proceedings.mlr.press/v130/lueckmann21a.html): context for neural posterior estimation and evaluation.
- [Conditional diffusions for amortized neural posterior estimation](https://proceedings.mlr.press/v258/chen25d.html): a related alternative architecture; not implemented here.

The flow is independently implemented in PyTorch. These references do not imply paper reproduction or equivalence to their benchmarks.
