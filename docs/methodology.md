# Computational methodology and assumptions

## Study scope

This project is a **synthetic-only computational study**. It generates its own acoustic-emission-like waveforms and labels. It does not use measured zirconia milling recordings and does not claim physical experiments on a milling machine, AE sensors, micro-CT, SEM, or physical dental restorations.

## Proposed method

The research concept compares two source explanations for a multi-channel acoustic observation:

- **Tool-contact hypothesis:** the event is explained by a source at or close to the current CNC tool-contact position.
- **Internal-source hypothesis:** the event is better explained by a source located within the remaining solid zirconia volume.

The remaining-stock geometry is updated along an illustrative straight milling lane. For every stage, the synthetic forward model estimates sensor travel times and gains from source-to-sensor distance, attenuation, and a sampled ray/void interaction penalty.

## Forward model

For source position (r), sensor position (s_i), wave speed (c), and sampled removed-material fraction (v_i), the illustrative arrival time is

[
	au_i = rac{|s_i-r|_2}{c} + eta v_i,
]

where (eta) is a configurable delay penalty. The gain is approximated by

[
A_i = rac{1}{sqrt{d_i}}exp(-alpha d_i)exp(-gamma v_i).
]

These equations are deliberately simple surrogate assumptions. They are not derived from a validated elastic-wave finite-element analysis of zirconia, a dental holder, or a milling machine.

Each event waveform is a damped sinusoidal transient with class-dependent illustrative frequency/decay characteristics, sensor-specific time delay and gain, a low-frequency fixture component, and additive Gaussian noise.

## Event classes

1. `tool_contact`: source sampled near the current tool-contact position.
2. `internal_crack`: source sampled within the remaining solid stock and away from the tool-contact position.
3. `chatter`: source sampled near the toolpath but with a different simulated temporal modulation.

These labels are assigned by the generator. They are not inferred from independent material inspection.

## Feature extraction and ML

Each sensor channel contributes RMS, peak amplitude, crest factor, dominant frequency, spectral centroid, spectral entropy, and energy. Pairwise onset-sample differences provide coarse inter-sensor timing features. Random Forest, Extra Trees, Histogram Gradient Boosting, and scaled Logistic Regression are compared using a stratified synthetic event split. An ablation compares AE-only features against AE features augmented by toolpath coordinates and simulated stock-removal progress. Separate Extra Trees, Random Forest, and multi-output Histogram Gradient Boosting regressors estimate source coordinates for synthetic internal-crack events using signal features and toolpath context.

## Localisation and source attribution

A grid-search inversion compares relative arrival times predicted for candidate internal source coordinates with measured synthetic onset samples. A tool-contact-only explanation is evaluated using candidate source positions close to the current toolpath contact point. The residual comparison is a proof-of-code exercise under the generator's assumptions.

The generator and inversion share the same propagation approximation. Consequently, low residuals or small localisation errors may reflect model consistency and should not be interpreted as independent validation or likely real-world accuracy.

## Validation boundaries

- All signals, labels, geometries, and source coordinates used for training/evaluation are synthetic.
- No experimental noise distribution has been measured for the intended dental milling system.
- The geometry update is a simple voxelised single-lane pocket, not a production CAD/CAM stock simulator.
- The acoustic forward model does not solve the elastic wave equation and omits anisotropy, mode conversion, complex boundaries, couplant effects, tool/holder transfer functions, and sensor response calibration.
- The localisation grid is coarse and computationally simple.
- Results do not establish patent novelty, inventive step, safety, clinical utility, industrial performance, or freedom to operate.

## Reproducibility

Use a fixed seed and retain `experiment_summary.json`, `classifier_metrics.json`, `localisation_results.json`, and `synthetic_event_metadata.csv` alongside plots. The summary explicitly records that the dataset is synthetic-only.
