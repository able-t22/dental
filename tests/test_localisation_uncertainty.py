import numpy as np

from dental_ae.acoustics import simulate_multichannel_event
from dental_ae.config import SimulationConfig
from dental_ae.geometry import RemainingStock
from dental_ae.localisation_uncertainty import leave_one_sensor_out_sensitivity


def test_leave_one_sensor_out_reports_sensitivity_not_probability():
    config = SimulationConfig()
    stock = RemainingStock(
        length_mm=config.length_mm, width_mm=config.width_mm, height_mm=config.height_mm,
        nx=config.nx, ny=config.ny, nz=config.nz,
    )
    source = np.array([18.0, 7.0, 4.0])
    signals, _ = simulate_multichannel_event(
        source, "internal_crack", stock, config, np.random.default_rng(9)
    )
    result = leave_one_sensor_out_sensitivity(
        signals, stock, config, grid_shape=(7, 5, 3), refinement_levels=0
    )
    assert result["leave_one_out_available"] is True
    assert len(result["leave_one_out_estimates_mm"]) == 5
    assert len(result["coordinate_std_mm"]) == 3
    assert result["sensitivity_spread_is_calibrated_confidence_interval"] is False
