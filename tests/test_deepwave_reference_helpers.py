import numpy as np
import pytest

from dental_ae.deepwave_reference import (
    align_inrepo_staggered_state_to_deepwave,
    layered_first_arrival_time_s,
    staggered_receiver_index_to_deepwave,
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



def test_deepwave_mapping_shifts_all_staggered_face_axes():
    shape = (2, 3, 5)  # [z, y, x]
    ramp_x = np.broadcast_to(np.arange(5, dtype=float)[None, None, :], shape).copy()
    ramp_y = np.broadcast_to((10*np.arange(3, dtype=float))[None, :, None], shape).copy()
    ramp_z = np.broadcast_to((100*np.arange(2, dtype=float)[:, None, None]), shape).copy()
    centre = np.full(shape, 9.0)
    state = {
        "vx_0": ramp_x,
        "vy_0": ramp_y,
        "vz_0": ramp_z,
        "sigmaxy_0": 1000 + ramp_x + ramp_y,
        "sigmaxz_0": 2000 + ramp_x + ramp_z,
        "sigmayz_0": 3000 + ramp_y + ramp_z,
        "sigmaxx_0": centre + 1,
    }
    mapped = align_inrepo_staggered_state_to_deepwave(state)

    np.testing.assert_array_equal(mapped["vx_0"][0, 0], [1, 2, 3, 4, 0])
    np.testing.assert_array_equal(mapped["vy_0"][0, :, 0], [10, 20, 0])
    np.testing.assert_array_equal(mapped["vz_0"][:, 0, 0], [100, 0])
    assert mapped["sigmaxy_0"][0, 0, 0] == 1011
    assert mapped["sigmaxy_0"][0, 1, 0] == 1021
    assert mapped["sigmaxz_0"][0, 0, 0] == 2101
    assert mapped["sigmayz_0"][0, 0, 0] == 3110
    np.testing.assert_array_equal(mapped["sigmaxx_0"], centre + 1)



def test_deepwave_receiver_index_shifts_with_recorded_velocity_component():
    assert staggered_receiver_index_to_deepwave("P", (12, 10, 65)) == (12, 10, 64)
    assert staggered_receiver_index_to_deepwave("SV", (12, 10, 65)) == (11, 10, 65)


def test_deepwave_receiver_index_rejects_invalid_component_or_edge():
    with pytest.raises(ValueError):
        staggered_receiver_index_to_deepwave("S", (12, 10, 65))
    with pytest.raises(ValueError):
        staggered_receiver_index_to_deepwave("SV", (0, 10, 65))


def test_deepwave_receiver_index_shifts_y_for_sh_component():
    assert staggered_receiver_index_to_deepwave("SH", (12, 10, 65)) == (12, 9, 65)
