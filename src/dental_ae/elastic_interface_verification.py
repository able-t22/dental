"""3-D interface, mode-conversion, free-surface and energy verification."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .elastic_verification import collocated_plane_wave_checks
from .staggered_elastic_reference import (
    StaggeredConfig3D,
    StaggeredElasticFDTD3D,
    isotropic_material,
    normal_incidence_coefficients,
    zoeppritz_psv,
)


def _two_materials():
    m1 = isotropic_material(6030.0, 211.0e9, 0.312)
    m2 = isotropic_material(1.12*6030.0, 0.72*211.0e9, 0.285)
    return m1, m2




def measure_heterogeneous_energy_stability(
    mode: str="P",
    nx: int=160,
    ny: int=4,
    nz: int=4,
    dx_mm: float=1.0,
    frequency_hz: float=280.0e3,
    steps: int=900,
) -> dict:
    """Track discrete energy for P/SV propagation across a two-layer interface."""
    if mode not in {"P","SV"}:
        raise ValueError("mode must be P or SV")
    dx=dx_mm*1e-3
    m1,m2=_two_materials()
    cfg=StaggeredConfig3D(
        shape=(nx,ny,nz),dx_m=dx,density_kg_m3=m1[0],
        young_modulus_pa=211.0e9,poisson_ratio=0.312,cfl_target=0.25
    )
    interface_index=nx//2
    solver=StaggeredElasticFDTD3D(cfg)
    solver.set_two_layer_x(interface_index,m1,m2)
    solver.initialize_plane_wave_packet(
        mode,frequency_hz,source_x_m=20.0*dx,sigma_x_m=5.0*dx,
        kz_mode=0,amplitude_m=1.0e-9
    )
    initial=solver.energy()
    values=np.empty(steps,dtype=float)
    for n in range(steps):
        solver.step()
        values[n]=solver.energy()
    return {
        "mode":mode,
        "grid_shape":[nx,ny,nz],
        "grid_spacing_mm":dx_mm,
        "interface_index_x":interface_index,
        "steps":steps,
        "cfl":solver.actual_cfl,
        "energy_max_over_initial":float(np.max(values)/(initial+1e-30)),
        "energy_min_over_initial":float(np.min(values)/(initial+1e-30)),
        "energy_final_over_initial":float(values[-1]/(initial+1e-30)),
        "finite_energy_history":bool(np.isfinite(values).all()),
        "evidence_type":"synthetic heterogeneous two-layer energy stability diagnostic",
    }


def measure_voxel_void_scattering(
    nx: int=96,
    ny: int=16,
    nz: int=16,
    dx_mm: float=0.5,
    frequency_hz: float=300.0e3,
    steps: int=3300,
    geometry: str="finite_slot",
) -> dict:
    """Compare P-packet receiver traces with and without a voxelised internal void."""
    dx=dx_mm*1e-3
    cfg=StaggeredConfig3D(
        shape=(nx,ny,nz),dx_m=dx,density_kg_m3=6030.0,
        young_modulus_pa=211.0e9,poisson_ratio=0.312,cfl_target=0.05
    )
    if geometry not in {"finite_slot","planar_slab","two_face_slot"}:
        raise ValueError("geometry must be 'finite_slot', 'two_face_slot' or 'planar_slab'")
    slot_x=(40,56)
    if geometry=="finite_slot":
        slot_y,slot_z=(4,12),(4,12)
    elif geometry=="two_face_slot":
        slot_y,slot_z=(4,12),(0,nz)
    else:
        slot_y,slot_z=(0,ny),(0,nz)
    source_x_index=20
    receiver_x_index=75
    receiver_y,receiver_z=ny//2,nz//2
    sigma_x=3.0e-3

    def run(with_void: bool):
        solver=StaggeredElasticFDTD3D(cfg)
        if with_void:
            solid=np.ones(cfg.shape,dtype=bool)
            solid[slot_x[0]:slot_x[1],slot_y[0]:slot_y[1],slot_z[0]:slot_z[1]]=False
            solver.set_solid_mask(solid)
        solver.initialize_plane_wave_packet(
            "P",frequency_hz,source_x_index*dx,sigma_x,
            kz_mode=0,amplitude_m=1.0e-9
        )
        initial_energy=solver.energy()
        trace=np.empty(steps,dtype=float)
        energy=np.empty(steps,dtype=float)
        checkpoints=[]
        for n in range(steps):
            solver.step()
            trace[n]=solver.vx[receiver_x_index,receiver_y,receiver_z]
            energy[n]=solver.energy()
            if (n+1)%100==0:
                checkpoints.append({
                    "step":n+1,
                    "energy_over_initial":float(energy[n]/(initial_energy+1e-30))
                })
        return {
            "trace":trace,
            "energy":energy,
            "initial_energy":initial_energy,
            "final_energy_ratio":float(energy[-1]/(initial_energy+1e-30)),
            "maximum_energy_ratio":float(np.max(energy)/(initial_energy+1e-30)),
            "minimum_energy_ratio":float(np.min(energy)/(initial_energy+1e-30)),
            "finite_energy":bool(np.isfinite(energy).all()),
            "surface_traction_residual":solver.maximum_voxel_mask_surface_traction(),
            "energy_checkpoints":checkpoints,
        }

    flat=run(False)
    void=run(True)
    flat_trace,void_trace=flat["trace"],void["trace"]
    difference=float(np.linalg.norm(void_trace-flat_trace)/
                     (np.linalg.norm(flat_trace)+1e-30))
    peak_flat=float(np.max(np.abs(flat_trace)))
    peak_void=float(np.max(np.abs(void_trace)))
    return {
        "evidence_type":"synthetic in-repository voxelised internal free-surface scattering test",
        "geometry":geometry,
        "grid_shape":[nx,ny,nz],
        "grid_spacing_mm":dx_mm,
        "frequency_hz":frequency_hz,
        "time_steps":steps,
        "cfl":cfg.cfl_target,
        "source_index_x":source_x_index,
        "receiver_index_xyz":[receiver_x_index,receiver_y,receiver_z],
        "void_slot_indices_xyz":{
            "x":[slot_x[0],slot_x[1]],
            "y":[slot_y[0],slot_y[1]],
            "z":[slot_z[0],slot_z[1]],
        },
        "void_slot_dimensions_mm":{
            "length":(slot_x[1]-slot_x[0])*dx_mm,
            "width":(slot_y[1]-slot_y[0])*dx_mm,
            "height":(slot_z[1]-slot_z[0])*dx_mm,
        },
        "receiver_peak_flat":peak_flat,
        "receiver_peak_void":peak_void,
        "void_to_flat_peak_ratio":peak_void/(peak_flat+1e-30),
        "relative_receiver_trace_difference":difference,
        "flat_energy_max_over_initial":flat["maximum_energy_ratio"],
        "void_energy_max_over_initial":void["maximum_energy_ratio"],
        "void_energy_min_over_initial":void["minimum_energy_ratio"],
        "stability_status":(
            "bounded_for_this_configuration"
            if void["maximum_energy_ratio"]<1.5
            else "UNSTABLE: energy_growth_exceeds_1.5x"
        ),
        "flat_energy_checkpoints":flat["energy_checkpoints"],
        "void_energy_checkpoints":void["energy_checkpoints"],
        "flat_energy_history_finite":flat["finite_energy"],
        "void_energy_history_finite":void["finite_energy"],
        "voxel_mask_surface_traction_residual":void["surface_traction_residual"],
        "limitations":[
            "The void is a rectangular staircase cavity within a homogeneous solid; it is not a measured toolpath or curved milled surface.",
            "Normal traction is imposed by odd ghost reflection at solid/void faces; shear stress edges adjacent to void are clamped to zero.",
            "This tests the in-repository staggered solver's voxel-mask free-boundary prototype, not the original collocated displacement solver.",
            "No physical specimen, fracture process, sensor or fixture is represented.",
        ],
    }

def measure_voxel_discrete_power_balance(
    geometry: str = "finite_slot",
    nx: int = 24,
    ny: int = 20,
    nz: int = 16,
    seed: int = 2026,
) -> dict:
    """Check the semi-discrete power identity on a voxelised free boundary.

    Independent random admissible velocity/stress fields are used so that the
    test exercises every active component, including xy shear at intersecting
    x/y faces. This is an algebraic operator check, not a wave-propagation run.
    """
    if geometry not in {"planar_slab", "two_face_slot", "finite_slot"}:
        raise ValueError("Unsupported voxel geometry")
    if min(nx, ny, nz) < 8:
        raise ValueError("Each grid dimension must be at least eight cells")
    cfg = StaggeredConfig3D(
        shape=(nx, ny, nz), dx_m=0.5e-3, cfl_target=0.05
    )
    solid = np.ones(cfg.shape, dtype=bool)
    x0, x1 = nx // 3, 2 * nx // 3
    if geometry == "planar_slab":
        y0, y1, z0, z1 = 0, ny, 0, nz
    elif geometry == "two_face_slot":
        y0, y1, z0, z1 = ny // 3, 2 * ny // 3, 0, nz
    else:
        y0, y1 = ny // 3, 2 * ny // 3
        z0, z1 = nz // 3, 2 * nz // 3
    solid[x0:x1, y0:y1, z0:z1] = False

    solver = StaggeredElasticFDTD3D(cfg)
    solver.set_solid_mask(solid)
    rng = np.random.default_rng(seed)
    for name in ("vx", "vy", "vz", "sxx", "syy", "szz", "sxy", "sxz", "syz"):
        getattr(solver, name)[:] = rng.normal(size=cfg.shape)
    solver._apply_solid_mask_to_wavefields()
    result = solver.instantaneous_power_balance()
    return {
        "geometry": geometry,
        "grid_shape": [nx, ny, nz],
        "seed": seed,
        **result,
        "evidence_type": "synthetic algebraic semi-discrete power-balance identity",
    }


def staggered_3d_operator_checks(
    grid_spacings_mm: tuple[float,...]=(2.0,1.0,0.5),
    wavelength_mm: float=24.0
) -> list[dict]:
    """Measure the 3-D staggered momentum operator's homogeneous P/S phase speeds."""
    if wavelength_mm<=0 or not grid_spacings_mm:
        raise ValueError("A positive wavelength and grid spacings are required")
    rows=[]
    for dx_mm in grid_spacings_mm:
        dx=dx_mm*1e-3
        nx=max(8,int(round(48e-3/dx)))
        cfg=StaggeredConfig3D(shape=(nx,4,4),dx_m=dx,cfl_target=0.25)
        solver=StaggeredElasticFDTD3D(cfg)
        k=2*np.pi/(wavelength_mm*1e-3)
        kh=2*np.sin(0.5*k*dx)/dx
        xc=(np.arange(nx)+0.5)*dx
        xf=np.arange(nx)*dx
        modes=[("P",cfg.cp_m_s),("S",cfg.cs_m_s)]
        for mode,speed in modes:
            if mode=="P":
                wave=np.cos(k*xc)
                solver.sxx[:]=((cfg.lambda_pa+2*cfg.mu_pa)*kh*wave)[:,None,None]
                solver.syy[:]=(cfg.lambda_pa*kh*wave)[:,None,None]
                solver.szz[:]=(cfg.lambda_pa*kh*wave)[:,None,None]
                accel=(solver.sxx-np.roll(solver.sxx,1,axis=0))/(dx*solver.rho_x)
                basis=np.sin(k*xf)[:,None,None]
            else:
                # sxy index i is differenced with i-1 at the vy location
                # x=(i+1/2)dx; place the analytic shear stress at x=(i+1)dx.
                x_shear=(np.arange(nx)+1.0)*dx
                wave=np.cos(k*x_shear)
                solver.sxy[:]=(cfg.mu_pa*kh*wave)[:,None,None]
                accel=(solver.sxy-np.roll(solver.sxy,1,axis=0))/(dx*solver.rho_y)
                basis=np.sin(k*xc)[:,None,None]
            basis_3d=np.broadcast_to(basis,solver.cfg.shape)
            omega_sq=-float(np.sum(basis_3d*accel)/
                             (np.sum(basis_3d*basis_3d)+1e-30))
            if omega_sq<=0:
                raise AssertionError(f"{mode} staggered operator produced non-positive omega squared")
            measured=float(np.sqrt(omega_sq)/k)
            expected=float(speed*kh/k)
            rows.append({
                "mode":mode,
                "grid_spacing_mm":float(dx_mm),
                "wavelength_mm":float(wavelength_mm),
                "continuum_speed_m_s":float(speed),
                "measured_staggered_operator_speed_m_s":measured,
                "expected_staggered_discrete_speed_m_s":expected,
                "relative_error_vs_continuum":abs(measured/speed-1.0),
                "relative_error_vs_staggered_symbol":abs(measured/expected-1.0),
            })
    for mode in ("P","S"):
        mr=sorted([r for r in rows if r["mode"]==mode],
                  key=lambda x:x["grid_spacing_mm"],reverse=True)
        for i,row in enumerate(mr):
            row["observed_spatial_error_order"]=None
            if i>0:
                prev=mr[i-1]
                row["observed_spatial_error_order"]=float(
                    np.log(prev["relative_error_vs_continuum"]/
                           max(row["relative_error_vs_continuum"],1e-30))/
                    np.log(prev["grid_spacing_mm"]/row["grid_spacing_mm"])
                )
    return rows


def compare_collocated_and_staggered_operators(
    grid_spacings_mm: tuple[float,...]=(2.0,1.0,0.5),
    wavelength_mm: float=24.0
) -> list[dict]:
    collocated=collocated_plane_wave_checks(grid_spacings_mm,wavelength_mm)
    staggered=staggered_3d_operator_checks(grid_spacings_mm,wavelength_mm)
    output=[]
    for c in collocated:
        s=next(r for r in staggered if r["mode"]==c["mode"]
               and r["grid_spacing_mm"]==c["grid_spacing_mm"])
        output.append({
            "mode":c["mode"],
            "grid_spacing_mm":c["grid_spacing_mm"],
            "continuum_speed_m_s":c["continuum_speed_m_s"],
            "collocated_phase_speed_m_s":c["measured_operator_phase_speed_m_s"],
            "staggered_phase_speed_m_s":s["measured_staggered_operator_speed_m_s"],
            "collocated_relative_error":c["relative_error_vs_continuum"],
            "staggered_relative_error":s["relative_error_vs_continuum"],
            "collocated_vs_symbol_error":c["relative_error_vs_discrete_symbol"],
            "staggered_vs_symbol_error":s["relative_error_vs_staggered_symbol"],
        })
    return output

def measure_normal_incidence_interface(
    mode: str = "P",
    nx: int = 180,
    dx_mm: float = 1.0,
    frequency_hz: float = 280.0e3,
) -> dict:
    """Measure reflected/transmitted particle velocity for a 3-D staggered-grid packet."""
    if mode not in {"P", "SV"}:
        raise ValueError("mode must be P or SV")
    dx = dx_mm*1e-3
    ny, nz = 4, 4
    # Preserve the physical layout when refining the grid.
    interface_i = int(round(90.0e-3/dx))
    source_x, sigma_x = 20.0e-3, 5.0e-3
    probe_left = int(round(48.0e-3/dx))
    probe_right = int(round(118.0e-3/dx))
    if nx <= max(interface_i+2,probe_right+2):
        raise ValueError("nx is too small for the fixed physical source/interface/receiver layout")
    m1, m2 = _two_materials()
    rho1, lam1, mu1 = m1
    rho2, lam2, mu2 = m2
    cp1, cs1 = np.sqrt((lam1+2*mu1)/rho1), np.sqrt(mu1/rho1)
    cp2, cs2 = np.sqrt((lam2+2*mu2)/rho2), np.sqrt(mu2/rho2)
    speed1, speed2 = (cp1,cp2) if mode=="P" else (cs1,cs2)
    z1, z2 = rho1*speed1, rho2*speed2
    expected_r = (z1-z2)/(z1+z2)
    expected_t = 2*z1/(z1+z2)
    t_inc = (probe_left*dx-source_x)/speed1
    t_ref = ((interface_i*dx-source_x)+(interface_i-probe_left)*dx)/speed1
    t_trans = ((interface_i*dx-source_x)/speed1
               +(probe_right-interface_i)*dx/speed2)
    stop_time = max(t_ref,t_trans)+4.0e-6
    cfg = StaggeredConfig3D(
        shape=(nx,ny,nz), dx_m=dx, density_kg_m3=rho1,
        young_modulus_pa=211.0e9, poisson_ratio=0.312, cfl_target=0.25
    )
    steps = int(np.ceil(stop_time/cfg.dt_s))
    component = 0 if mode=="P" else 2

    def execute(with_interface: bool, point: int):
        fields = None
        solver = StaggeredElasticFDTD3D(cfg, fields)
        if with_interface:
            solver.set_two_layer_x(interface_i,m1,m2)
        solver.initialize_plane_wave_packet(
            mode,frequency_hz,source_x,sigma_x,kz_mode=0,amplitude_m=1.0e-9
        )
        trace = np.zeros(steps,dtype=float)
        for it in range(steps):
            solver.step()
            trace[it] = (solver.vx[point,ny//2,nz//2] if component==0
                         else solver.vz[point,ny//2,nz//2])
        return trace

    ref_left = execute(False,probe_left)
    int_left = execute(True,probe_left)
    ref_right = execute(False,probe_right)
    int_right = execute(True,probe_right)
    time = np.arange(steps)*cfg.dt_s

    def peak(trace, centre, half_width=1.6e-6):
        mask = np.abs(time-centre) <= half_width
        if not np.any(mask):
            raise RuntimeError("Measurement window lies outside the simulated trace")
        return float(np.max(np.abs(trace[mask])))

    incident = peak(ref_left,t_inc)
    reflected_signal = int_left-ref_left
    reflected = peak(reflected_signal,t_ref)
    transmitted = peak(int_right,t_trans)
    unimpeded = peak(ref_right,(probe_right*dx-source_x)/speed1)
    measured_r = reflected/incident if incident>0 else float("nan")
    measured_t = transmitted/unimpeded if unimpeded>0 else float("nan")
    reference = normal_incidence_coefficients(rho1,speed1,rho2,speed2)
    return {
        "mode":mode,
        "grid_shape":[nx,ny,nz],
        "grid_spacing_mm":dx_mm,
        "frequency_hz":frequency_hz,
        "incident_arrival_us":t_inc*1e6,
        "reflected_arrival_us":t_ref*1e6,
        "transmitted_arrival_us":t_trans*1e6,
        "measured_abs_particle_velocity_reflection":measured_r,
        "measured_abs_particle_velocity_transmission":measured_t,
        "analytic_signed_particle_velocity_reflection":expected_r,
        "analytic_particle_velocity_transmission":expected_t,
        "absolute_reflection_error":abs(measured_r-abs(expected_r)),
        "absolute_transmission_error":abs(measured_t-expected_t),
        "analytic_energy_balance":reference["energy_balance"],
        "incident_peak_velocity_m_s":incident,
        "reflection_peak_velocity_m_s":reflected,
        "transmission_peak_velocity_m_s":transmitted,
        "evidence_type":"synthetic staggered-grid normal-incidence experiment",
    }


def measure_free_surface_sh(
    nx: int=8, ny: int=8, nz: int=80, dx_mm: float=1.0,
    frequency_hz: float=200.0e3
) -> dict:
    """Measure SH particle-velocity reflection from the discrete traction-free z=0 face."""
    dx=dx_mm*1e-3
    cfg=StaggeredConfig3D(
        shape=(nx,ny,nz),dx_m=dx,free_surface_top=True,cfl_target=0.25
    )
    solver=StaggeredElasticFDTD3D(cfg)
    cs=cfg.cs_m_s
    source_z=25*dx
    receiver_k=10
    sigma=3.0*dx
    k=2.0*np.pi*frequency_hz/cs
    zc=(np.arange(nz)+0.5)*dx
    zf=np.arange(nz)*dx
    envc=np.exp(-0.5*((zc-source_z)/sigma)**2)
    envf=np.exp(-0.5*((zf-source_z)/sigma)**2)
    velocity_amp=1.0e-3
    # SH wave travels towards -z: sigma_xz / v_x = +rho*cS.
    solver.vx[:]=velocity_amp*(envc*np.cos(k*zc))[None,None,:]
    solver.sxz[:]=cfg.density_kg_m3*cs*velocity_amp*(envf*np.cos(k*zf))[None,None,:]
    solver.sxz[:,:,0]=0.0
    incident_time=(source_z-(receiver_k+0.5)*dx)/cs
    reflected_time=(source_z+(receiver_k+0.5)*dx)/cs
    stop_time=reflected_time+2.0e-6
    steps=int(np.ceil(stop_time/cfg.dt_s))
    trace=np.empty(steps,dtype=float)
    energy=np.empty(steps,dtype=float)
    for it in range(steps):
        solver.step()
        trace[it]=solver.vx[nx//2,ny//2,receiver_k]
        energy[it]=solver.energy()
    time=np.arange(steps)*cfg.dt_s
    def max_window(center):
        mask=np.abs(time-center)<1.0e-6
        return float(np.max(np.abs(trace[mask])))
    incident=max_window(incident_time)
    reflected=max_window(reflected_time)
    return {
        "grid_shape":[nx,ny,nz],
        "grid_spacing_mm":dx_mm,
        "frequency_hz":frequency_hz,
        "incident_arrival_us":incident_time*1e6,
        "reflected_arrival_us":reflected_time*1e6,
        "measured_abs_SH_velocity_reflection":reflected/(incident+1e-30),
        "ideal_abs_SH_velocity_reflection":1.0,
        "maximum_surface_traction":solver.maximum_top_traction(),
        "energy_max_over_initial":float(np.max(energy)/(energy[0]+1e-30)),
        "energy_final_over_initial":float(energy[-1]/(energy[0]+1e-30)),
        "evidence_type":"synthetic traction-free staggered-grid SH reflection",
    }


def measure_oblique_mode_conversion(
    incident_mode: str,
    with_interface: bool = True,
    nx: int=88, ny: int=4, nz: int=24, dx_mm: float=1.0,
    frequency_hz: float=500.0e3
) -> dict:
    """Measure converted P/S content from a 3-D oblique packet, against homogeneous control."""
    dx=dx_mm*1e-3
    interface_i=44
    m1,m2=_two_materials()
    rho1,lam1,mu1=m1
    rho2,lam2,mu2=m2
    cfg=StaggeredConfig3D(
        shape=(nx,ny,nz),dx_m=dx,density_kg_m3=rho1,
        young_modulus_pa=211.0e9,poisson_ratio=0.312,cfl_target=0.25
    )
    source_x=12*dx
    sigma_x=5*dx
    solver=StaggeredElasticFDTD3D(cfg)
    if with_interface:
        solver.set_two_layer_x(interface_i,m1,m2)
    init=solver.initialize_plane_wave_packet(
        incident_mode,frequency_hz,source_x,sigma_x,kz_mode=1,amplitude_m=1.0e-9
    )
    # Stop after the reflected packet is travelling into the left half and the
    # transmitted packet has entered the right half, but before periodic wraparound.
    c1=init["cp_m_s"] if incident_mode=="P" else init["cs_m_s"]
    horizontal_speed=c1*np.cos(np.radians(init["incident_angle_deg"]))
    travel=(interface_i*dx-source_x)/max(horizontal_speed,1.0)
    stop_time=travel+2.8e-6
    steps=int(np.ceil(stop_time/cfg.dt_s))
    for _ in range(steps):
        solver.step()
    div,curl=solver.psv_measures()
    # The P/SV decomposition is evaluated in windows away from the interface and
    # away from the initial source. A P wave is divergence-dominated; SV is curl-dominated.
    left=slice(20,interface_i-3)
    right=slice(interface_i+3,nx-5)
    def e(a,region):
        return float(np.sum(a[region,:,:]**2))
    div_l,curl_l=e(div,left),e(curl,left)
    div_r,curl_r=e(div,right),e(curl,right)
    total=div_l+curl_l+div_r+curl_r+1e-30
    converted="SV" if incident_mode=="P" else "P"
    converted_energy=(curl_l+curl_r) if converted=="SV" else (div_l+div_r)
    incident_energy=(div_l+div_r) if incident_mode=="P" else (curl_l+curl_r)
    return {
        "incident_mode":incident_mode,
        "converted_mode":converted,
        "with_interface":with_interface,
        "incident_angle_deg":init["incident_angle_deg"],
        "frequency_hz":frequency_hz,
        "snapshot_time_us":steps*cfg.dt_s*1e6,
        "left_divergence_energy_proxy":div_l,
        "left_curl_energy_proxy":curl_l,
        "right_divergence_energy_proxy":div_r,
        "right_curl_energy_proxy":curl_r,
        "converted_mode_fraction_of_div_curl_proxy":converted_energy/total,
        "div_curl_total_proxy":total,
        "evidence_type":"synthetic 3-D staggered-grid oblique interface packet",
    }



def measure_periodic_energy_stability(
    nx: int=64, ny: int=6, nz: int=8, dx_mm: float=1.0,
    frequency_hz: float=250.0e3, steps: int=300
) -> dict:
    """Track discrete kinetic+elastic energy for an unforced periodic P packet."""
    dx=dx_mm*1e-3
    cfg=StaggeredConfig3D(shape=(nx,ny,nz),dx_m=dx,cfl_target=0.25)
    solver=StaggeredElasticFDTD3D(cfg)
    solver.initialize_plane_wave_packet(
        "P",frequency_hz,source_x_m=20.0*dx,sigma_x_m=5.0*dx,kz_mode=0
    )
    initial=solver.energy()
    values=np.empty(steps,dtype=float)
    for i in range(steps):
        solver.step()
        values[i]=solver.energy()
    return {
        "grid_shape":[nx,ny,nz],
        "grid_spacing_mm":dx_mm,
        "steps":steps,
        "cfl":solver.actual_cfl,
        "energy_max_over_initial":float(np.max(values)/(initial+1e-30)),
        "energy_min_over_initial":float(np.min(values)/(initial+1e-30)),
        "energy_final_over_initial":float(values[-1]/(initial+1e-30)),
        "finite_energy_history":bool(np.isfinite(values).all()),
        "evidence_type":"synthetic periodic homogeneous energy-stability diagnostic",
    }

def run_3d_interface_verification(output_dir="elastic_interface_verification") -> dict:
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    normal_p=measure_normal_incidence_interface("P",nx=360,dx_mm=0.5)
    normal_sv=measure_normal_incidence_interface("SV",nx=360,dx_mm=0.5)
    free=measure_free_surface_sh()
    periodic_energy=measure_periodic_energy_stability()
    heterogeneous_energy=[
        measure_heterogeneous_energy_stability("P"),
        measure_heterogeneous_energy_stability("SV"),
    ]
    voxel_slab=measure_voxel_void_scattering(geometry="planar_slab")
    voxel_two_face=measure_voxel_void_scattering(geometry="two_face_slot")
    voxel_void=measure_voxel_void_scattering(geometry="finite_slot")
    voxel_power_balance=[
        measure_voxel_discrete_power_balance(geometry=name,seed=2026+i)
        for i,name in enumerate(("planar_slab","two_face_slot","finite_slot"))
    ]
    operator_comparison=compare_collocated_and_staggered_operators()
    oblique_p=measure_oblique_mode_conversion("P",True)
    oblique_p_control=measure_oblique_mode_conversion("P",False)
    oblique_sv=measure_oblique_mode_conversion("SV",True)
    oblique_sv_control=measure_oblique_mode_conversion("SV",False)
    # The 3-D P/SV conversion outputs are energy proxies. Compare interface cases
    # with homogeneous controls; do not call them calibrated Zoeppritz coefficients.
    mode_conversion=[
        {"incident":"P","converted":"SV",
         "interface_proxy":oblique_p["converted_mode_fraction_of_div_curl_proxy"],
         "homogeneous_control_proxy":oblique_p_control["converted_mode_fraction_of_div_curl_proxy"],
         "interface_to_control_ratio":oblique_p["converted_mode_fraction_of_div_curl_proxy"]/
             max(oblique_p_control["converted_mode_fraction_of_div_curl_proxy"],1e-30)},
        {"incident":"SV","converted":"P",
         "interface_proxy":oblique_sv["converted_mode_fraction_of_div_curl_proxy"],
         "homogeneous_control_proxy":oblique_sv_control["converted_mode_fraction_of_div_curl_proxy"],
         "interface_to_control_ratio":oblique_sv["converted_mode_fraction_of_div_curl_proxy"]/
             max(oblique_sv_control["converted_mode_fraction_of_div_curl_proxy"],1e-30)},
    ]
    if any(row["interface_to_control_ratio"] <= 1.2 for row in mode_conversion):
        raise AssertionError("Oblique two-material case did not separate from its homogeneous conversion control")
    # Analytic traction-continuity reference for the same two material parameter sets.
    omega=2*np.pi*500.0e3
    kz=2*np.pi/(24.0e-3)
    zoeppritz={}
    for mode in ("P","SV"):
        z=zoeppritz_psv(omega,kz,mode,_two_materials()[0],_two_materials()[1])
        zoeppritz[mode]={k: ({"real":v.real,"imag":v.imag} if isinstance(v,complex) else v)
                         for k,v in z.items()}
    report={
        "evidence_type":"synthetic 3-D staggered-grid interface/free-surface numerical verification",
        "reference_solver":"Independent 3-D velocity-stress staggered-grid isotropic elastic FDTD",
        "normal_incidence_P":normal_p,
        "normal_incidence_SV":normal_sv,
        "free_surface_SH":free,
        "periodic_energy_stability":periodic_energy,
        "heterogeneous_interface_energy_stability":heterogeneous_energy,
        "voxel_planar_slab_scattering":voxel_slab,
        "voxel_two_face_scattering":voxel_two_face,
        "voxel_void_scattering":voxel_void,
        "voxel_discrete_power_balance":voxel_power_balance,
        "operator_dispersion_comparison":operator_comparison,
        "oblique_P_incident":oblique_p,
        "oblique_P_homogeneous_control":oblique_p_control,
        "oblique_SV_incident":oblique_sv,
        "oblique_SV_homogeneous_control":oblique_sv_control,
        "mode_conversion_summary":mode_conversion,
        "analytic_zoeppritz_psv":zoeppritz,
        "limitations":[
            "The independent reference is a research implementation of a 3-D staggered velocity-stress scheme; it is not an externally certified code.",
            "The two-layer test is isotropic, welded and planar, with periodic lateral boundaries.",
            "The 3-D mode-conversion fractions use divergence/curl field-energy proxies, not a calibrated P/S modal-flux decomposition.",
            "The oblique simulations are narrow-band finite packets, not monochromatic plane waves.",
            "The free-surface test is an SH packet at a flat top boundary; it does not represent complex milled cavity geometry.",
            "The current interface simulations do not validate anisotropic zirconia, grain boundaries, attenuation, fracture-source physics, fixture/sensor coupling or actual milling.",
            "Energy is a discrete diagnostic; the simple staggered update and free-surface ghost treatment require further independent verification."
        ]
    }
    (out/"elastic_interface_verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    rows=[
        {"case":"normal_P",**{k:v for k,v in normal_p.items() if isinstance(v,(int,float))}},
        {"case":"normal_SV",**{k:v for k,v in normal_sv.items() if isinstance(v,(int,float))}},
        {"case":"free_surface_SH",**{k:v for k,v in free.items() if isinstance(v,(int,float))}},
        {"case":"periodic_energy",**{k:v for k,v in periodic_energy.items() if isinstance(v,(int,float))}},
    ]
    pd.DataFrame(rows).to_csv(out/"normal_interface_free_surface_metrics.csv",index=False)
    pd.DataFrame(mode_conversion).to_csv(out/"mode_conversion_metrics.csv",index=False)
    pd.DataFrame(heterogeneous_energy).to_csv(out/"heterogeneous_energy_metrics.csv",index=False)
    pd.DataFrame([voxel_slab]).to_csv(out/"voxel_planar_slab_scattering_metrics.csv",index=False)
    pd.DataFrame([voxel_two_face]).to_csv(out/"voxel_two_face_scattering_metrics.csv",index=False)
    pd.DataFrame([voxel_void]).to_csv(out/"voxel_void_scattering_metrics.csv",index=False)
    pd.DataFrame(voxel_power_balance).to_csv(out/"voxel_discrete_power_balance_metrics.csv",index=False)
    pd.DataFrame(operator_comparison).to_csv(out/"operator_dispersion_comparison.csv",index=False)
    comp_frame=pd.DataFrame(operator_comparison)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for mode in ("P","S"):
        sub=comp_frame[comp_frame["mode"]==mode]
        ax.loglog(sub["grid_spacing_mm"],sub["collocated_relative_error"],"o-",
                  label=f"{mode} collocated")
        ax.loglog(sub["grid_spacing_mm"],sub["staggered_relative_error"],"s--",
                  label=f"{mode} staggered")
    ax.set_xlabel("Grid spacing (mm)");ax.set_ylabel("Relative phase-speed error")
    ax.set_title("Homogeneous 3-D operator dispersion comparison")
    ax.grid(True,which="both",alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(out/"collocated_vs_staggered_dispersion.png",dpi=170);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,4.5))
    labels=["P → SV","SV → P"]
    interface=[r["interface_proxy"] for r in mode_conversion]
    control=[r["homogeneous_control_proxy"] for r in mode_conversion]
    x=np.arange(2)
    ax.bar(x-.18,control,width=.36,label="Homogeneous control")
    ax.bar(x+.18,interface,width=.36,label="Two-material interface")
    ax.set_xticks(x,labels);ax.set_ylabel("Divergence/curl energy proxy fraction")
    ax.set_title("Oblique 3-D mode-conversion diagnostic")
    ax.grid(axis="y",alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(out/"mode_conversion_diagnostic.png",dpi=170);plt.close(fig)
    return report
