# Non-Bayesian inverse prediction: inverse operator and standalone PINN

Two explicit deterministic routes are available. Neither computes a posterior density, draws posterior samples, calls the conditional generative model or uses a Bayesian inference algorithm. Both identify the physical parameters of the existing diffusion-reaction PDE from sparse measurements and a known source.

| Route | What happens for a new measurement set | Offline labels | Output |
|---|---|---|---|
| Physics-informed inverse operator | One deterministic neural evaluation | Synthetic physical-parameter labels during training | Point estimate `(D,k)` and a reconstructed field |
| Per-case inverse PINN | Optimize a new coordinate network and two physical parameters | No parameter/full-field labels for that case | Point estimate `(D,k)` and its fitted field |

The operator is a physics-regularized DeepONet inverse pipeline, not a reproduction of the original FNO-based PINO. The standalone PINN is a conventional deterministic PDE-constrained inverse solve. The previously implemented conditional posterior generator remains a separate optional method.

## 1. Trained inverse operator

```text
20 sparse observations + known source + known noise scale
                           ↓
              deterministic inverse encoder
                           ↓
               bounded physical parameters D,k
                           ↓
           differentiable forward DeepONet decoder
                           ↓
             reconstructed continuous field u(x,t)
```

The inverse encoder is a width-96 two-hidden-layer SiLU network. Its two sigmoid outputs map into the declared parameter bounds. It reads 20 measurements, three known source coefficients and `log(sigma)`; standardization is fitted only on training inputs. The decoder is the project's forward DeepONet and starts from the existing physics-trained checkpoint. Both the encoder and decoder are updated during joint continuation.

The joint loss is:

```text
mean(((predicted_parameters - labels) / parameter_range)^2)
  + 10 * mean((decoded_sensor_values - noisy_measurements)^2)
  + 0.02 * mean(PDE_residual^2)
```

PDE residuals use the **predicted** parameters, not the true training parameters. Automatic differentiation propagates that loss through the state decoder and into the inverse encoder. Initial/boundary values remain exact by construction. A small residual is a soft consistency check, not a physical error certificate.

This is a supervised, physics-regularized inverse model: synthetic parameter labels are used. It is not presented as parameter-label-free operator learning. Training reuses only the numerical simulation cases from the earlier generative study, not that study's posterior samples or densities. The standalone operator does not import or load the flow model.

### Training and comparison

- 6,000 training cases, 600 validation cases, and 128 held-out test cases.
- Independent observation noise augmentation in the supported known-noise range `[0.01,0.03]`.
- A 3,000-step supervised encoder warm-up; the decoder is unchanged during warm-up.
- Two 2,500-step continuations from identical weights: parameter+observation loss only, and the same losses plus PDE regularization.
- Identical supervised minibatches/noise streams; a separate RNG stream draws physics collocation points.
- Validation parameter MSE selects checkpoints. Held-out test labels do not choose checkpoints.

**Baseline naming:** the saved `data_only` branch means *no additional PDE residual during continuation*. Both branches inherit the same physics-pretrained decoder. It is not a physics-free, from-scratch baseline, and matching optimizer steps does not match derivative computation or total wall time.

### Predict without optimization or sampling

```bash
python -m opentwin.solve_inverse --method operator --observations results/observations.npz --source 2.1 0.15 -0.12 --sigma 0.01 --output outputs/operator_inverse.npz
```

The inference file needs only `coordinates[20,2]` and `measurements[20]`. Observation positions/order must match the trained layout; source/noise must lie in the declared domain. Output contains point parameters, a 129×81 queried field, decoded sensor values and JSON diagnostics. Add `--verify` to independently replay the predicted parameters through the 129-node numerical solver. Numerical replay is an optional check, not part of direct neural inference.

To reproduce offline training and its benchmark:

```bash
python -m opentwin.train_inverse_operator --output outputs/inverse_operator
```

Its default `results/conditional/simulations.npz` input is a cache of physical simulation pairs, reused to avoid duplicating solver work. Its directory name does not mean the inverse model performs conditional-density or Bayesian inference. The benchmark reads only physical parameters, noiseless observations and noise scales from that cache.

## 2. Standalone per-case inverse PINN

```bash
python -m opentwin.solve_inverse --method pinn --observations results/observations.npz --source 2.1 0.15 -0.12 --steps 3000 --verify --output outputs/pinn_inverse.npz
```

The PINN jointly optimizes a coordinate MLP and two bounded physical parameters using `100 * observation_MSE + PDE_residual_MSE`. It receives no generating parameter labels, field labels, posterior samples or trained inverse-operator weights. The default physical initialization is the midpoint `(0.105,1.4)`; `--initial D k` allows an explicitly supplied interior starting point. The implementation does not silently initialize from the known answer.

Unlike the learned encoder, this route accepts arbitrary finite observation coordinates inside `[0,1]²`; sufficient information to identify both parameters is still required. Changing geometry does not create additional learned generalization evidence. Each measurement set requires a new optimization, and convergence is not guaranteed. Its `--sigma` option is not used to construct a likelihood; this PINN uses the fixed loss weight above.

The command exports the fitted field/parameters, JSON diagnostics and a `.pt` checkpoint for the fitted case. Optional replay uses the known source and predicted parameters only; generating parameters are used exclusively for benchmark error reporting.

## Limits and interpretation

Both routes give **point estimates**, not confidence/credible intervals or calibrated uncertainty. The source is assumed known. All benchmark data is synthetic; the model is not a calibrated electrochemical device.

The inverse encoder's parameter outputs are restricted to `D ∈ [0.03,0.18]`, `k ∈ [0.3,2.5]`. Its lower-D test is deliberately **outside the output bounds**, so it cannot recover those diffusivities by construction. That negative control exposes a support limitation; it is not a neutral extrapolation benchmark. The encoder does not automatically detect when an unseen device lies outside those bounds.

Noise and parameter trade-offs can produce similar observations from different parameter pairs. Better state/PDE fit need not imply more accurate parameters. The measured report therefore separates parameter error, residual, neural sensor fit and independent numerical replay, and does not claim that adding the PDE term always improves inversion.

See [measured non-Bayesian results](../results/deterministic-inverse.md). Related context: [PINNs for solution/discovery](https://maziarraissi.github.io/PINNs/) and [physics-informed deep inverse operator networks](https://arxiv.org/abs/2412.03161). This is an independent implementation with synthetic-label supervision, not a reproduction of the latter's label-free method.
