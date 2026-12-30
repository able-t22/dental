import numpy as np

from dental_ae.elastic_fdtd import ElasticConfig, extract_elastic_features


def test_elastic_feature_extractor_returns_finite_matrix():
    x = np.random.default_rng(1).normal(size=(4, 5, 3, 32))
    features = extract_elastic_features(x)
    assert features.shape[0] == 4
    assert features.ndim == 2
    assert np.isfinite(features).all()


def test_sensor_layout_scales_with_geometry_and_remains_distinct():
    cfg = ElasticConfig(length_mm=44.0, width_mm=33.0, height_mm=12.0)
    assert len(cfg.sensors_mm) == 5
    assert len(set(cfg.sensors_mm)) == 5
    assert cfg.sensors_mm[1][0] > cfg.length_mm



def test_small_cross_condition_validation_writes_metrics(tmp_path):
    from dental_ae.elastic_validation import run_elastic_validation

    result = run_elastic_validation(
        output_dir=tmp_path, seed=19, train_per_class=2, test_per_class=1
    )
    assert result["evidence_type"] == "synthetic vector-elastodynamic cross-condition study"
    assert len(result["metrics"]) == 4
    assert (tmp_path / "elastic_cross_condition_validation.json").is_file()
    assert (tmp_path / "elastic_cross_condition_metrics.csv").is_file()
