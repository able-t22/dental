# Rank-aware traction-free cavity-junction prototype

This research increment belongs to the zirconia dental-milling acoustic-emission project. It adds a local mathematical prototype and an evidence audit for intersecting 3-D cavity faces.

## Contents

- `src/dental_ae/junction_traction.py`: traction matrices and the compliance-metric projector for simultaneous face constraints.
- `tests/test_junction_traction.py`: six algebraic unit tests.
- `scripts/audit_junction_receivers.py`: reproducible metrics and plot from a supplied matched local-solver/Deepwave receiver CSV.
- `independent_validation/junction_traction/`: specification, milestone report, raw two-face boundedness metrics, and recalculated receiver audit summaries.

## Verification

From the repository root:

```bash
python -m pytest -q
python scripts/audit_junction_receivers.py /path/to/deepwave_finite_slot_matched_receiver_traces.csv
```

The full matched receiver time-series CSV is not duplicated in this branch; the archived audit summary is committed under `deepwave_audit/`. Supply the original trace CSV to regenerate the metrics and figure.

The six projector tests verify local algebraic properties only. They do not show that the projector is integrated into the staggered-grid solver or establish a global energy estimate.

## Evidence boundary

One archived voxelised two-face cavity run remained bounded for 3,300 steps. The matched Deepwave audit has close agreement at the near receiver and primary-arrival agreement at the downstream receiver, but a substantial full-window downstream waveform mismatch remains. The saved comparison also has an outer-boundary mismatch (periodic local solver versus Deepwave PML), so the late tail cannot be attributed uniquely to the cavity junction.

The next engineering task is solver integration with compatible face/edge/corner traces and an adjoint/SBP momentum closure, followed by matched-boundary, three-component receiver validation. No physical zirconia milling experiment is claimed.
