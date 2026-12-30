import pytest

from dental_ae.deepwave_reference import layered_first_arrival_time_s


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
