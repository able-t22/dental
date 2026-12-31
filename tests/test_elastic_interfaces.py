import numpy as np
import pytest

from dental_ae.staggered_elastic_reference import (
    StaggeredConfig3D,
    StaggeredElasticFDTD3D,
    isotropic_material,
    normal_incidence_coefficients,
    zoeppritz_psv,
)
from dental_ae.elastic_interface_verification import (
    measure_free_surface_sh,
    measure_normal_incidence_interface,
    measure_oblique_mode_conversion,
)


def materials():
    return (
        isotropic_material(6030.0, 211e9, 0.312),
        isotropic_material(6753.6, 0.72*211e9, 0.285),
    )


def test_3d_staggered_homogeneous_p_wave_energy_is_finite_and_bounded():
    cfg=StaggeredConfig3D(shape=(48,6,8),dx_m=1e-3,cfl_target=0.25)
    solver=StaggeredElasticFDTD3D(cfg)
    solver.initialize_plane_wave_packet("P",250e3,source_x_m=15e-3,sigma_x_m=5e-3,kz_mode=0)
    energies=[]
    for _ in range(180):
        solver.step()
        energies.append(solver.energy())
    energies=np.asarray(energies)
    assert np.isfinite(energies).all()
    assert np.min(energies)>0
    assert np.max(energies)/energies[0] < 1.12


def test_normal_incidence_impedance_coefficients_conserve_energy():
    m1,m2=materials()
    rho1,lam1,mu1=m1
    rho2,lam2,mu2=m2
    cp1=np.sqrt((lam1+2*mu1)/rho1)
    cp2=np.sqrt((lam2+2*mu2)/rho2)
    r=normal_incidence_coefficients(rho1,cp1,rho2,cp2)
    assert abs(r["energy_balance"]-1.0)<1e-12
    assert r["particle_velocity_reflection"]>0
    assert r["transmitted_energy_fraction"]>0


def test_zoeppritz_same_material_has_no_conversion():
    m1,_=materials()
    r=zoeppritz_psv(2*np.pi*500e3,100.0,"P",m1,m1)
    assert abs(r["reflected_P"])<1e-10
    assert abs(r["reflected_SV"])<1e-10
    assert abs(r["transmitted_P"]-1.0)<1e-10
    assert abs(r["transmitted_SV"])<1e-10
    assert r["displacement_traction_residual"]<1e-9


def test_zoeppritz_oblique_interface_predicts_p_sv_conversion_both_directions():
    m1,m2=materials()
    omega=2*np.pi*500e3
    kz=2*np.pi/24e-3
    p=zoeppritz_psv(omega,kz,"P",m1,m2)
    sv=zoeppritz_psv(omega,kz,"SV",m1,m2)
    assert abs(p["reflected_SV"])+abs(p["transmitted_SV"])>1e-3
    assert abs(sv["reflected_P"])+abs(sv["transmitted_P"])>1e-3
    assert p["displacement_traction_residual"]<1e-8
    assert sv["displacement_traction_residual"]<1e-8


def test_3d_staggered_normal_incidence_reflection_transmission():
    p=measure_normal_incidence_interface("P",nx=180,dx_mm=1.0,frequency_hz=280e3)
    assert 0.02 < p["measured_abs_particle_velocity_reflection"] < 0.2
    assert 0.65 < p["measured_abs_particle_velocity_transmission"] < 1.45
    assert p["absolute_reflection_error"] < 0.08
    assert p["absolute_transmission_error"] < 0.35


def test_traction_free_surface_enforces_zero_traction_and_reflects_sh():
    r=measure_free_surface_sh(nx=6,ny=6,nz=72,dx_mm=1.0,frequency_hz=200e3)
    assert r["maximum_surface_traction"] == 0.0
    assert 0.45 < r["measured_abs_SH_velocity_reflection"] < 1.6
    assert np.isfinite(r["energy_max_over_initial"])



def test_periodic_staggered_energy_remains_bounded():
    from dental_ae.elastic_interface_verification import measure_periodic_energy_stability

    result=measure_periodic_energy_stability(nx=48,ny=6,nz=8,dx_mm=1.0,steps=180)
    assert result["finite_energy_history"]
    assert result["energy_max_over_initial"] < 1.12
    assert result["cfl"] < 0.5



def test_collocated_and_staggered_3d_operator_dispersion_are_compared():
    from dental_ae.elastic_interface_verification import compare_collocated_and_staggered_operators

    rows=compare_collocated_and_staggered_operators((2.0,1.0,0.5),24.0)
    assert len(rows)==6
    for row in rows:
        assert row["collocated_vs_symbol_error"]<1e-8
        assert row["staggered_vs_symbol_error"]<1e-8, str(row)
        assert row["staggered_relative_error"]<row["collocated_relative_error"]



def test_heterogeneous_interface_energy_remains_finite_and_bounded():
    from dental_ae.elastic_interface_verification import measure_heterogeneous_energy_stability

    for mode in ("P", "SV"):
        result = measure_heterogeneous_energy_stability(
            mode=mode, nx=96, ny=4, nz=4, dx_mm=1.0, steps=300
        )
        assert result["finite_energy_history"]
        assert result["energy_min_over_initial"] > 0.0
        assert result["energy_max_over_initial"] < 1.25
        assert result["cfl"] < 0.5



def test_oblique_packet_velocity_components_use_correct_staggered_z_locations():
    cfg = StaggeredConfig3D(
        shape=(48, 4, 96),
        dx_m=0.5e-3,
        cfl_target=0.25,
    )
    solver = StaggeredElasticFDTD3D(cfg)
    frequency = 300e3
    source_x = 10e-3
    sigma_x = 2.5e-3
    amplitude = 1e-9
    init = solver.initialize_plane_wave_packet(
        "P", frequency, source_x, sigma_x, kz_mode=1, amplitude_m=amplitude
    )

    i, j, k = 20, 1, 13
    dx = cfg.dx_m
    omega = 2 * np.pi * frequency
    kx = init["kx_rad_m"]
    kz = init["kz_rad_m"]
    wave_number = init["wavenumber_rad_m"]
    px, pz = kx / wave_number, kz / wave_number

    # vx: x-face, z-cell-centre
    x_vx = i * dx
    z_vx = (k + 0.5) * dx
    env_vx = np.exp(-0.5 * ((x_vx - source_x) / sigma_x) ** 2)
    expected_vx = -omega * amplitude * px * env_vx * np.cos(kx*x_vx + kz*z_vx)

    # vz: x-cell-centre, z-face
    x_vz = (i + 0.5) * dx
    z_vz = k * dx
    env_vz = np.exp(-0.5 * ((x_vz - source_x) / sigma_x) ** 2)
    expected_vz = -omega * amplitude * pz * env_vz * np.cos(kx*x_vz + kz*z_vz)

    assert solver.vx[i, j, k] == pytest.approx(expected_vx, rel=1e-12, abs=1e-15)
    assert solver.vz[i, j, k] == pytest.approx(expected_vz, rel=1e-12, abs=1e-15)



def test_voxelised_corner_operator_satisfies_discrete_power_identity():
    cfg=StaggeredConfig3D(shape=(16,12,10),dx_m=0.5e-3,cfl_target=0.05)
    solver=StaggeredElasticFDTD3D(cfg)
    solid=np.ones(cfg.shape,dtype=bool)
    solid[5:10,3:9,2:8]=False
    solver.set_solid_mask(solid)
    rng=np.random.default_rng(271828)
    solver.vx[:]=rng.normal(size=cfg.shape)
    solver.vy[:]=rng.normal(size=cfg.shape)
    solver.vz[:]=rng.normal(size=cfg.shape)
    solver.sxx[:]=rng.normal(size=cfg.shape)*solid
    solver.syy[:]=rng.normal(size=cfg.shape)*solid
    solver.szz[:]=rng.normal(size=cfg.shape)*solid
    solver.sxy[:]=rng.normal(size=cfg.shape)*solver.solid_edge_xy
    solver.sxz[:]=rng.normal(size=cfg.shape)*solver.solid_edge_xz
    solver.syz[:]=rng.normal(size=cfg.shape)*solver.solid_edge_yz
    solver.vx[~solver.solid_face_x]=0.0
    solver.vy[~solver.solid_face_y]=0.0
    solver.vz[~solver.solid_face_z]=0.0
    result=solver.discrete_power_balance()
    assert result["relative_power_balance_residual"] < 1e-12, str(result)


@pytest.mark.parametrize("geometry",["two_face_slot","finite_slot"])
def test_intersecting_voxel_free_surfaces_remain_energy_stable(geometry):
    from dental_ae.elastic_interface_verification import measure_voxel_void_scattering

    result=measure_voxel_void_scattering(
        nx=96,ny=16,nz=16,dx_mm=0.5,steps=3300,geometry=geometry
    )
    assert result["flat_energy_history_finite"]
    assert result["void_energy_history_finite"]
    assert result["void_energy_max_over_initial"] < 1.5, str(result["void_energy_checkpoints"])
    assert result["voxel_mask_surface_traction_residual"] == 0.0
    assert np.isfinite(result["relative_receiver_trace_difference"])


def test_voxelised_internal_free_surface_planar_slab_is_stable():
    from dental_ae.elastic_interface_verification import measure_voxel_void_scattering

    result = measure_voxel_void_scattering(
        nx=96, ny=16, nz=16, dx_mm=0.5, steps=3300, geometry="planar_slab"
    )
    assert result["flat_energy_history_finite"]
    assert result["void_energy_history_finite"]
    assert result["void_energy_max_over_initial"] < 1.5
    assert result["voxel_mask_surface_traction_residual"] == 0.0
    assert np.isfinite(result["relative_receiver_trace_difference"])


def test_voxelised_internal_free_surface_finite_slot_is_finite_at_short_horizon():
    from dental_ae.elastic_interface_verification import measure_voxel_void_scattering

    result = measure_voxel_void_scattering(
        nx=96, ny=16, nz=16, dx_mm=0.5, steps=300, geometry="finite_slot"
    )
    assert result["flat_energy_history_finite"]
    assert result["void_energy_history_finite"]
    assert result["voxel_mask_surface_traction_residual"] == 0.0
    assert np.isfinite(result["relative_receiver_trace_difference"])
