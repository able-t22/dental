import numpy as np

from dental_ae.elastic_fdtd import ElasticConfig, ElasticWaveFDTD, generate_elastic_dataset
from dental_ae.geometry import RemainingStock


def test_ytzp_reference_properties_and_cfl():
    cfg = ElasticConfig(n_samples=24)
    assert 6700 < cfg.p_wave_speed_m_s < 7300
    assert 3400 < cfg.s_wave_speed_m_s < 3900
    assert cfg.cfl <= cfg.cfl_target + 1e-12
    assert cfg.cfl < 0.5
    assert cfg.zirconia_density_kg_m3 == 6030.0


def test_three_component_waveforms_are_finite():
    cfg = ElasticConfig(n_samples=24)
    stock = RemainingStock()
    stock.advance(10.0)
    solver = ElasticWaveFDTD(stock, cfg, np.random.default_rng(6))
    waveform = solver.simulate(
        np.array([18.0, 8.0, 4.0]), "internal_crack",
        np.random.default_rng(7), crack_normal=np.array([1.0, 0.0, 0.0])
    )
    assert waveform.shape == (5, 3, 24)
    assert np.isfinite(waveform).all()
    assert np.max(np.abs(waveform)) > 0.1


def test_crack_normal_changes_synthetic_radiation_pattern():
    cfg = ElasticConfig(n_samples=24)
    stock = RemainingStock()
    stock.advance(10.0)
    solver = ElasticWaveFDTD(stock, cfg, np.random.default_rng(8))
    point = np.array([18.0, 8.0, 4.0])
    first = solver.simulate(point, "internal_crack", np.random.default_rng(20),
                            crack_normal=np.array([1.0, 0.0, 0.0]))
    second = solver.simulate(point, "internal_crack", np.random.default_rng(20),
                             crack_normal=np.array([0.0, 0.0, 1.0]))
    assert not np.allclose(first, second)


def test_generated_data_is_synthetic_and_has_three_labels():
    signals, metadata, _ = generate_elastic_dataset(1, ElasticConfig(n_samples=24), seed=10)
    assert signals.shape == (3, 5, 3, 24)
    assert set(metadata.event_class) == {"tool_contact", "internal_crack", "chatter"}
    assert metadata.simulation_only.all()
    assert np.isfinite(signals).all()
