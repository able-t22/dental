# Zirconia Dental Milling — Synthetic AE Research Prototype

**Working invention title:** *System and Method for Toolpath-Constrained Dual-Hypothesis Acoustic Emission Inversion and Progressive 3D Subsurface Crack-Source Tracking in Zirconia Dental Milling.*

This repository contains a reproducible, **synthetic-only computational study** of a proposed acoustic-emission (AE) monitoring concept for zirconia dental milling.

## Evidence boundary

- All AE waveforms, event labels, source coordinates, toolpath stages, and crack trajectories in this project are generated synthetically.
- No physical zirconia milling, sensor acquisition, micro-CT/SEM inspection, or hardware prototype is claimed.
- The propagation model is a simplified ray/attenuation surrogate. It is not a validated elastic-wave finite-element model.
- Numerical results measure model behaviour within the simulator only. They do not demonstrate real-world crack-detection performance.
- Published material properties, where used, are simulation assumptions and do not make the generated waveforms experimental data.
- This code does not establish patent novelty, inventive step, freedom to operate, clinical utility, or VIT IDF acceptance.

## Research workflow

1. Generate synthetic tool-contact, internal-crack, and chatter events.
2. Simulate multi-sensor propagation using source-to-sensor distance, attenuation, and a remaining-stock ray/void penalty.
3. Update a voxelised remaining-stock geometry along an illustrative milling path.
4. Extract time-domain, spectral, and inter-sensor features.
5. Compare baseline event classifiers and AE-only versus toolpath-conditioned feature sets.
6. Estimate source coordinates using supervised regression and a grid-based TDOA-style inversion.
7. Compare tool-contact-only and internal-source acoustic hypotheses.
8. Simulate temporal source tracks and export figures, metrics, and metadata.

## Quick start

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
python scripts/run_experiments.py --samples 1800 --localisation-samples 60 --output outputs
```

## Repository layout

- `src/dental_ae/`: synthetic data, geometry, acoustic surrogate, features, models, localisation, tracking and plotting.
- `scripts/run_experiments.py`: reproducible experiment entry point.
- `tests/`: unit tests.
- `docs/methodology.md`: equations, assumptions and limitations.
- `docs/idf_notes.md`: draft IDF evidence notes.
- `research_outputs/`: one recorded synthetic-only demonstration run and figures.

## Reproducibility

The experiment runner accepts a random seed, writes JSON/CSV summaries, and saves plots. Keep the run configuration and evidence limitations alongside every reported result. The held-out split is a split within the synthetic generator distribution, not independent physical validation.

## Responsible interpretation

Do not describe synthetic metrics as actual milling experiments, measured acoustic emissions, validated crack detection, or physical prototype results. Before making practical claims, the concept requires an independently validated acoustic forward model and experiments using real zirconia specimens with independently confirmed crack ground truth.
