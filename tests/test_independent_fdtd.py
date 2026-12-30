import numpy as np

from dental_ae.fdtd_forward import FDTDConfig, ScalarAcousticFDTD, generate_independent_dataset
from dental_ae.geometry import RemainingStock


def test_fdtd_time_step_is_stable_and_signals_are_finite():
    config = FDTDConfig(n_samples=48)
    assert config.cfl_number < 1.0
    stock = RemainingStock()
    rng = np.random.default_rng(4)
    solver = ScalarAcousticFDTD(stock, config, rng)
    waveform = solver.simulate(np.array([18.0, 8.0, 4.0]), "internal_crack", rng)
    assert waveform.shape == (5, 48)
    assert np.isfinite(waveform).all()
    assert np.max(np.abs(waveform)) > 0.1


def test_independent_dataset_has_three_labels_and_common_sensor_layout():
    config = FDTDConfig(n_samples=48)
    signals, metadata, used_config = generate_independent_dataset(1, seed=12, fdtd_config=config)
    assert signals.shape == (3, 5, 48)
    assert set(metadata.event_class) == {"tool_contact", "internal_crack", "chatter"}
    assert metadata.simulation_only.all()
    assert used_config.sensor_positions_mm == config.sensor_positions_mm
