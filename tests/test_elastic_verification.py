import numpy as np

from dental_ae.elastic_verification import (
    collocated_plane_wave_checks,
    staggered_grid_reference_checks,
)


def test_3d_collocated_operator_recovers_p_s_discrete_speeds_and_polarisation():
    rows = collocated_plane_wave_checks((2.0, 1.0), wavelength_mm=24.0)
    assert len(rows) == 4
    for row in rows:
        assert row["relative_error_vs_discrete_symbol"] < 1e-8
        assert row["cross_polarisation_leakage"] < 1e-8
        assert row["operator_travel_time_20mm_us"] > 0


def test_independent_staggered_grid_p_s_reference_is_second_order():
    rows = staggered_grid_reference_checks((1.0, 0.5, 0.25), wavelength_mm=24.0)
    assert len(rows) == 6
    for mode in ("P", "S"):
        mode_rows = [r for r in rows if r["mode"] == mode]
        errors = [r["relative_displacement_error_at_quarter_period"] for r in mode_rows]
        assert errors[0] > errors[1] > errors[2]
        order = mode_rows[-1]["observed_displacement_error_order"]
        assert 1.8 < order < 2.2
        assert all(r["one_dimensional_cfl"] < 0.36 for r in mode_rows)
        assert all(np.isfinite(r["relative_phase_speed_error"]) for r in mode_rows)



def test_verification_runner_writes_reproducible_outputs(tmp_path):
    from dental_ae.elastic_verification import run_elastic_verification

    result = run_elastic_verification(tmp_path, seed=31)
    assert result["evidence_type"].startswith("synthetic/numerical verification")
    assert 6700 < result["p_wave_speed_m_s"] < 7300
    assert 3400 < result["s_wave_speed_m_s"] < 3900
    assert (tmp_path / "elastic_verification.json").is_file()
    assert (tmp_path / "collocated_plane_wave_checks.csv").is_file()
    assert (tmp_path / "staggered_grid_reference_checks.csv").is_file()
    assert (tmp_path / "collocated_plane_wave_grid_convergence.png").is_file()
