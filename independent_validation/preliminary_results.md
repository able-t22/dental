# Cross-forward-model validation — preliminary synthetic run

**Evidence type:** synthetic cross-forward-model validation only. No physical milling or measured AE data were used.

## Configuration

- Ray-model training dataset: 600 generated events (450 train / 150 held-out).
- Independent FDTD test dataset: 6 events per class per condition (18 events per condition).
- Event classes: tool contact, internal crack, chatter.
- FDTD conditions: nominal; 2× noise; wave speed −8%; 2× spatial heterogeneity.
- Sensor count and nominal sensor coordinate/order were kept consistent between forward models.
- This particular local run skipped the waveform-inversion stress test; the GitHub experiment workflow enables that test by default.

## Event-classification transfer

| Test domain | Events | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Ray-model held-out split | 150 | 0.967 | 0.967 |
| Independent FDTD nominal | 18 | 0.611 | 0.514 |
| Independent FDTD, 2× noise | 18 | 0.444 | 0.348 |
| Independent FDTD, wave speed −8% | 18 | 0.667 | 0.556 |
| Independent FDTD, 2× heterogeneity | 18 | 0.611 | 0.514 |

## Ray-trained coordinate regressor evaluated on FDTD crack events

| FDTD condition | Crack test events | Mean 3D error (mm) | Median (mm) | 90th percentile (mm) |
|---|---:|---:|---:|---:|
| Nominal | 6 | 12.715 | 11.299 | 19.402 |
| 2× noise | 6 | 14.017 | 14.419 | 17.011 |
| Wave speed −8% | 6 | 16.408 | 13.286 | 25.721 |
| 2× heterogeneity | 6 | 14.985 | 13.591 | 21.758 |

## Interpretation

This small study shows a clear synthetic domain gap: high classification scores within the ray generator do not transfer to the independent FDTD generator. It also shows that a coordinate regressor trained on ray-generated signals does not yet provide reliable localisation on FDTD-generated signals.

This is an important negative result. It suggests that the classifier and coordinate model are learning generator-specific signal characteristics and that the acoustic inverse model needs stronger physics, calibration and domain-robust features.

## Limitations

1. Every event is simulated.
2. The FDTD implementation solves a scalar acoustic wave equation, not vector elastodynamics.
3. The FDTD mesh is coarse (2 mm by default), with assumed fixture and removed-stock properties.
4. Only six crack events per FDTD condition were used for coordinate error, so tail estimates are unstable.
5. The ray and FDTD models are both simplified abstractions, not independent experimental ground truth.
6. These values must not be represented as real zirconia milling detection accuracy.

The GitHub experiment workflow runs a larger FDTD sample and also enables the ray waveform inverse on FDTD signals. Use its uploaded artifact for the run-specific result files.
