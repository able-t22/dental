import numpy as np

from dental_ae.config import SimulationConfig
from dental_ae.dataset import generate_dataset, make_toolpath_stage
from dental_ae.geometry import RemainingStock
from dental_ae.track_attribution import classify_trajectory_source, kalman_random_walk_smoother
from dental_ae.waveform_inversion import localise_waveforms


def test_waveform_inversion_returns_valid_source_and_diagnostics():
    config = SimulationConfig()
    signals, metadata, _ = generate_dataset(30, config, seed=121)
    row = metadata.iloc[1]
    stock, tool = make_toolpath_stage(float(row.toolpath_progress_x_mm), RemainingStock())
    point, loss, details = localise_waveforms(
        signals[1], stock, config, grid_shape=(7, 5, 3), refine=False
    )
    assert point.shape == (3,)
    assert np.isfinite(point).all() and np.isfinite(loss)
    assert details["candidate_points_evaluated"] > 0


def test_waveform_inversion_handles_four_non_coplanar_sensors():
    base = SimulationConfig()
    ids = (0, 1, 3, 4)
    config = SimulationConfig(sensor_positions_mm=tuple(base.sensor_positions_mm[i] for i in ids))
    signals, metadata, _ = generate_dataset(30, config, seed=122)
    row = metadata.iloc[1]
    stock, _ = make_toolpath_stage(float(row.toolpath_progress_x_mm), RemainingStock())
    point, _, details = localise_waveforms(signals[1], stock, config, grid_shape=(7, 5, 3), refine=False)
    assert point.shape == (3,)
    assert len(details["active_sensor_indices"]) == 4


def test_sequence_model_separates_idealised_tool_and_internal_paths():
    rng = np.random.default_rng(4)
    tool = np.column_stack([np.linspace(4, 36, 8), np.full(8, 15.0), np.full(8, 6.0)])
    tool_obs = tool + np.array([0.4, -0.2, 0.1]) + rng.normal(0, 0.2, tool.shape)
    crack = np.column_stack([np.full(8, 18.0), np.full(8, 7.0), np.linspace(3, 3.5, 8)])
    crack_obs = crack + rng.normal(0, 0.2, crack.shape)
    assert classify_trajectory_source(tool_obs, tool)["decision"] == "tool_contact_track"
    assert classify_trajectory_source(crack_obs, tool)["decision"] == "internal_crack_track"


def test_random_walk_filter_returns_shapes():
    points = np.array([[1, 2, 3], [1.2, 2.1, 3], [1.1, 2, 3.1]])
    smoothed, cov = kalman_random_walk_smoother(points)
    assert smoothed.shape == points.shape
    assert cov.shape == (3, 3, 3)
