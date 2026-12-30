# Computational methodology and assumptions

## 1. Study scope and evidence boundary

This project is a **synthetic-only computational study**. It generates acoustic-emission-like waveforms, source locations, toolpath stages and labels. It does not use measured zirconia milling recordings and does not claim physical experiments on a milling machine, AE sensors, micro-CT, SEM or dental restorations.

The current acoustic model is a simplified ray/attenuation surrogate. It is not a finite-element solution of the elastic wave equation and has not been validated against an actual zirconia blank, fixture, sensor or mill.

## 2. Remaining-stock geometry

A voxelised rectangular stock model is updated along an illustrative single-lane pocket toolpath. At each simulated stage, voxels in the tool-removal region are marked as removed. The geometry is used to constrain candidate internal-source locations and to estimate a sampled ray/void fraction between a candidate source and each virtual sensor.

This is an educational stock-state proxy, not a production CAD/CAM stock simulator.

## 3. Synthetic acoustic forward model

For source position (r), sensor position (s_i), wave speed (c), and sampled removed-material fraction (v_i), the travel time is approximated as

[
	au_i = rac{|s_i-r|_2}{c}+eta v_i.
]

Signal amplitude is approximated by

[
A_i = d_i^{-1/2}exp(-alpha d_i)exp(-gamma v_i),
]

where (d_i=|s_i-r|_2). The parameter (eta) is a delay penalty, while (alpha) and (gamma) control attenuation. All values are illustrative simulation assumptions.

Each event is represented by a class-parameterised damped sinusoidal transient. Tool-contact, internal-crack and chatter classes use different illustrative frequency, decay and modulation ranges. Sensor-specific arrival delays and gains are applied, followed by fixture-like sinusoidal interference and additive Gaussian noise.

## 4. Event classification

Features include per-sensor RMS, peak amplitude, crest factor, dominant frequency, spectral centroid, spectral entropy and energy, plus pairwise onset-sample differences. Random Forest, Extra Trees, Histogram Gradient Boosting and scaled Logistic Regression are compared on a stratified held-out synthetic event split. An ablation compares AE-only features with AE features augmented by toolpath coordinates and simulated stock-removal progress.

The class labels come directly from the simulator. They are not verified by independent crack inspection.

## 5. 3D waveform-coherence localisation

For each candidate source location, the forward model predicts relative sensor delays. The recorded synthetic channels are shifted according to those delays and compared using normalised inter-channel waveform coherence. A median across active sensor pairs is used as the objective. The candidate location with the highest aggregate coherence is selected by a coarse-to-fine spatial search.

This is an inverse problem under a simplified model. The synthetic signal generator and inverse solver share important assumptions, creating an inverse-crime risk. Localisation error therefore measures internal consistency of the synthetic method, not expected real-world accuracy.

A source-exclusion region around the milling toolpath can be applied when evaluating internal-source hypotheses. Its radius is a user-defined simulation prior; it is not a validated physical crack-distance threshold.

## 6. Dual-hypothesis source attribution

The tool-contact hypothesis evaluates coherence for candidate source points close to the current tool-contact position. The internal-source hypothesis evaluates coherence at the estimated subsurface source position. The difference between these scores is compared with a fixed ambiguity threshold.

The score margin is not a calibrated probability. The system can return an ambiguous decision when the hypotheses are insufficiently separated. The internal source position supplied to this comparison is itself estimated by the synthetic inversion.

## 7. Temporal source attribution

For a sequence of source estimates (z_t) and toolpath positions (p_t), two models are compared:

- Tool-contact model: (z_t-p_t) remains near a constant spatial offset, with heavy-tailed residuals.
- Internal-source model: successive (z_t) positions follow a slowly evolving random walk, with heavy-tailed innovations.

Student-t log scores are normalised for a model-relative score comparison. A Kalman random-walk smoother provides a smoothed trajectory and local covariance-based spread. Normalised scores are not calibrated posterior probabilities unless their likelihood assumptions are empirically calibrated.

## 8. Sensor-subset sensitivity

The optional leave-one-sensor-out diagnostic repeats the waveform-coherence inversion after omitting each virtual sensor while retaining at least four sensors. The coordinate spread, covariance of estimates, and distances from the full-array estimate are reported.

This is a sensor-leverage sensitivity diagnostic only. It is not a calibrated confidence interval or a guarantee of spatial uncertainty coverage.

Run it after generating a synthetic dataset:

```bash
python scripts/run_sensor_sensitivity.py --input research_outputs_v2 --events 3
```

## 9. Robustness studies

The v2 experiment includes synthetic perturbations for:
- wave-speed mismatch,
- increased additive noise,
- increased attenuation,
- one virtual sensor omitted,
- stale versus updated stock geometry,
- trajectory observation noise,
- internal-source trajectory drift.

The localisation perturbations modify the synthetic forward generator or the inverse configuration. The trajectory-noise sweep directly generates source trajectories with injected coordinate noise and is not a model of measured AE-derived tracks.

Mean, median and 90th-percentile localisation errors are retained to expose outliers.

## 10. Validation boundaries and next technical work

- All signals, labels, geometries and source coordinates are synthetic.
- No experimental noise distribution has been measured for the intended dental milling system.
- The geometry update is a voxelised single-lane pocket, not a production CAD/CAM simulator.
- The acoustic model omits elastic wave modes, anisotropy, mode conversion, realistic boundaries, couplant effects, sensor response, holder transfer functions, and calibrated material microstructure.
- The forward generator and inverse model share assumptions; independent forward-model validation is required to reduce inverse-crime risk.
- Sensor-subset spread and model score margins are diagnostics, not calibrated confidence or probability.
- Results do not establish patent novelty, inventive step, safety, clinical utility, industrial performance or freedom to operate.

A credible next scientific validation stage would replace the ray surrogate with a validated 3D elastic-wave FEM or measured Green's-function model, then compare against actual zirconia milling signals and independently confirmed crack ground truth.
