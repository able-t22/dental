# Draft IDF evidence notes (synthetic-only)

## Working title

System and Method for Toolpath-Constrained Dual-Hypothesis Acoustic Emission Inversion and Progressive 3D Subsurface Crack-Source Tracking in Zirconia Dental Milling.

## Proposed technical concept

The computational concept compares a tool-contact-only explanation of multi-sensor acoustic-emission observations with an internal-source explanation. The analysis uses simulated CNC tool-contact coordinates and a voxelised remaining-stock geometry updated over successive toolpath stages. An internal-source hypothesis is evaluated through relative sensor-arrival residuals and candidate-source inversion. Separately, a trajectory-consistency analysis compares estimated source tracks with the moving toolpath and with a slowly evolving internal-source trajectory.

## What has been implemented

- Synthetic waveform generation for tool-contact, internal-crack, and chatter classes.
- Simplified multi-sensor propagation using distance, attenuation, and a geometry-dependent ray/void penalty.
- Toolpath-stage-dependent stock removal in a voxelised single-lane pocket model.
- Time/frequency and inter-sensor feature extraction.
- Supervised synthetic event classification and a toolpath-context ablation.
- Supervised synthetic 3D coordinate regression for internal-source events.
- TDOA-style grid inversion with continuous refinement.
- Tool-contact versus internal-source residual comparison.
- Synthetic temporal track generation and a simple source-trajectory consistency heuristic.
- Automated figures and machine-readable JSON/CSV outputs.

## Evidence that may be reported

Only report actual values from a recorded experiment run, accompanied by its seed, sample count, train/test split, model settings, and the fact that all data are synthetic. Keep the synthetic-only limitation beside every metric and graph. Do not describe this as physical crack detection, real milling validation, sensor validation, or a hardware prototype.

## Technical limitations requiring disclosure

1. The forward model is a simplified ray/attenuation surrogate; it is not a validated elastic-wave FEM model.
2. The material is represented using a uniform illustrative wave speed and attenuation coefficient; zirconia microstructure, phase composition, anisotropy, porosity, temperature, and residual stress are not calibrated.
3. The stock-removal model is a single straight milling lane, not a production CAD/CAM simulation.
4. The simulated signals are class-parameterised damped wavelets with additive noise; they are not measured AE signals.
5. The inversion uses the same propagation assumptions as the generator, so its errors are not independent physical validation.
6. Synthetic train/test splits measure generalisation within the simulator distribution only.
7. The temporal track heuristic is preliminary and requires a richer sequence study before any strong claim of crack tracking is made.

## Suggested next scientific validation steps (not yet performed)

- Replace the ray surrogate with a 3D elastic-wave FEM or validated Green's-function model.
- Perform sensitivity analysis across wave speed, attenuation, coupling, sensor response, and geometry uncertainty.
- Use independent forward-model assumptions for generator and inverse solver to reduce the inverse crime.
- Run hold-out tests over source locations, stock states, and parameter ranges not seen during training.
- Validate the method with real zirconia milling signals and independently confirmed crack ground truth before asserting practical performance.

This document is a technical draft, not legal advice or a patentability opinion.
