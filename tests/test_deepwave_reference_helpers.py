import numpy as np
import pytest

from dental_ae.deepwave_reference import (
    align_inrepo_staggered_state_to_deepwave,
    layered_first_arrival_time_s,
)


def test_first_arrival_time_uses_grid_indices_and_si_units():
    dx = 0.5e-3
    cp1 = 6985.8
    cp2 = 5600.0
    # source x=20, interface x=80, receiver x=95
    expected = (60 * dx) / cp1 + (15 * dx) / cp2
    actual = layered_first_arrival_time_s(20, 95, 80, dx, cp1, cp2)
    assert actual == pytest.approx(expected)
    assert actual * 1e6 == pytest.approx(5.64, rel=0.06)


def test_first_arrival_time_for_receiver_before_interface():
    dx = 0.5e-3
    expected = 45 * dx / 3650.0
    actual = layered_first_arrival_time_s(20, 65, 80, dx, 3650.0, 3650.0)
    assert actual == pytest.approx(expected)


def test_first_arrival_rejects_nonpositive_speeds():
    with pytest.raises(ValueError):
        layered_first_arrival_time_s(20, 95, 80, 0.5e-3, 0.0, 3650.0)



def test_deepwave_mapping_shifts_only_x_face_fields():
    ramp = np.broadcast_to(np.arange(5, dtype=float), (2, 3, 5)).copy()
    centre = np.full((2, 3, 5), 9.0)
    state = {
        "vx_0": ramp,
        "sigmaxy_0": ramp + 10,
        "sigmaxz_0": ramp + 20,
        "vy_0": centre,
        "sigmaxx_0": centre + 1,
    }
    mapped = align_inrepo_staggered_state_to_deepwave(state)
    np.testing.assert_array_equal(mapped["vx_0"][0, 0], [1, 2, 3, 4, 0])
    np.testing.assert_array_equal(mapped["sigmaxy_0"][0, 0], [11, 12, 13, 14, 0])
    np.testing.assert_array_equal(mapped["sigmaxz_0"][0, 0], [21, 22, 23, 24, 0])
    np.testing.assert_array_equal(mapped["vy_0"], centre)
    np.testing.assert_array_equal(mapped["sigmaxx_0"], centre + 1)
