import numpy as np

from dental_ae.acoustics import propagation_delays_and_gains
from dental_ae.config import EVENT_CLASSES, SimulationConfig
from dental_ae.dataset import generate_dataset
from dental_ae.features import extract_features
from dental_ae.geometry import RemainingStock
from dental_ae.localisation import localise_from_arrivals


def test_stock_geometry_changes_with_toolpath_progress():
    stock = RemainingStock()
    before = stock.occupancy.copy()
    stock.advance(20.0)
    assert np.count_nonzero(stock.occupancy != before) > 0


def test_synthetic_dataset_shapes_and_labels():
    config = SimulationConfig()
    signals, metadata, delays = generate_dataset(90, config, seed=11)
    assert signals.shape == (90, len(config.sensor_positions_mm), config.n_samples)
    assert delays.shape == (90, len(config.sensor_positions_mm))
    assert set(metadata.event_class.unique()) == set(EVENT_CLASSES)
    assert metadata.simulation_only.all()


def test_feature_extraction_is_finite():
    config = SimulationConfig()
    signals, _, _ = generate_dataset(30, config, seed=4)
    features, names = extract_features(signals, config.sample_rate_hz)
    assert features.shape[0] == 30
    assert features.shape[1] == len(names)
    assert np.isfinite(features).all()


def test_localisation_returns_valid_point():
    config = SimulationConfig()
    stock = RemainingStock()
    source = np.array([18.0, 8.0, 4.0])
    delays, _ = propagation_delays_and_gains(source, config.sensor_positions, stock, config)
    point, residual_us = localise_from_arrivals(delays / config.dt_s, stock, config, grid_shape=(9, 7, 5))
    assert 0 <= point[0] <= stock.length_mm
    assert 0 <= point[1] <= stock.width_mm
    assert 0 <= point[2] <= stock.height_mm
    assert residual_us >= 0
