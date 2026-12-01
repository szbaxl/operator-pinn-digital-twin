# Learned project checkpoints

`operator.pt` contains the 14,209-parameter physics-informed DeepONet, architecture dimensions and ordered input schema. `inverse_pinn.pt` contains the observation-conditioned inverse PINN and its known source coefficients. Both are trained from scratch on synthetic data by this project; no external pretrained weights are embedded.

`conditional_flow.pt` contains the separately trained 125,196-parameter conditional RealNVP posterior generator, training-only condition normalization, physical bounds, fixed sensor geometry and known-noise range. Use `python -m opentwin.sample_posterior` to generate posterior samples without evaluating the PDE. Its training corpus consists of fresh numerical simulation pairs, not posterior-grid samples. See [conditional-generation methods](../docs/conditional-generation.md).

Load using `torch.load(path, map_location="cpu", weights_only=True)`. The operator is evaluated through `python -m opentwin.predict`. All physical variables are dimensionless, and the ordered parameter schema is `D,k,a0,a1,a2`. Weight and result-file checksums are in `manifest.json`.

The weights are MIT-licensed research artifacts. They do not represent an electrochemical device calibration, a general-purpose pretrained foundation model or a physically certified simulator. See [methods](../docs/methods.md), [measured results](../results/benchmark.md) and [reproduction](../docs/reproduce.md).
