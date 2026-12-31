"""External full-3D staggered-grid benchmark using Deepwave.

Deepwave is imported lazily so the core project remains usable without PyTorch.
This experiment compares a synthetic two-layer P-wave interface with an
independently maintained 3-D velocity-stress staggered-grid propagator.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _materials():
    from .elastic_fdtd import ElasticConfig
    cfg = ElasticConfig()
    rho1 = cfg.zirconia_density_kg_m3
    lam1, mu1 = cfg.lame(cfg.zirconia_young_modulus_pa, cfg.zirconia_poisson_ratio)
    rho2 = 1.12*rho1
    lam2, mu2 = cfg.lame(0.72*cfg.zirconia_young_modulus_pa, 0.285)
    return (rho1,lam1,mu1),(rho2,lam2,mu2)



def layered_first_arrival_time_s(
    source_index: int,
    receiver_index: int,
    interface_index: int,
    grid_spacing_m: float,
    speed_material_1_m_s: float,
    speed_material_2_m_s: float,
) -> float:
    """Travel time from a source index to a receiver through one planar interface."""
    if grid_spacing_m <= 0 or speed_material_1_m_s <= 0 or speed_material_2_m_s <= 0:
        raise ValueError("Grid spacing and wave speeds must be positive")
    if source_index < 0 or receiver_index < 0 or interface_index < 0:
        raise ValueError("Grid indices cannot be negative")
    if receiver_index <= interface_index:
        return abs(receiver_index - source_index) * grid_spacing_m / speed_material_1_m_s
    return (
        abs(interface_index - source_index) * grid_spacing_m / speed_material_1_m_s
        + abs(receiver_index - interface_index) * grid_spacing_m / speed_material_2_m_s
    )

def run_deepwave_interface_reference(
    output_dir="deepwave_reference",
    dx_mm: float=0.5,
    nt: int=1400,
    dt_ns: float=10.0,
    accuracy: int=4,
    pml_width: int=8,
) -> dict:
    """Run Deepwave's independent 3-D elastic solver on a two-layer planar interface."""
    try:
        import torch
        import deepwave
    except ImportError as exc:
        raise RuntimeError(
            "The external benchmark requires PyTorch and Deepwave; install using pip install torch deepwave."
        ) from exc

    if accuracy not in (2,4,6,8) or nt<100 or dx_mm<=0 or dt_ns<=0:
        raise ValueError("Invalid Deepwave simulation settings")
    torch.set_num_threads(max(1,min(4,torch.get_num_threads())))
    dtype=torch.float32
    device=torch.device("cpu")
    dx=dx_mm*1e-3
    dt=dt_ns*1e-9
    # Deepwave model dimension order is [z,y,x].
    nz,ny,nx=48,48,160
    source_x=30
    interface_x=90
    receiver_left_x=70
    receiver_right_x=110
    cz,cy=nz//2,ny//2
    source_span=range(cy-7,cy+8)
    source_depth=cz
    source_coords=np.asarray(
        [[z,y,source_x] for z in range(cz-7,cz+8) for y in source_span],
        dtype=np.int64
    )
    receiver_coords=np.asarray(
        [[cz,cy,receiver_left_x],[cz,cy,receiver_right_x]],dtype=np.int64
    )
    m1,m2=_materials()
    rho1,lam1,mu1=m1
    rho2,lam2,mu2=m2
    # Frequency-limited, zero-mean force pulse.
    frequency=350.0e3
    t=np.arange(nt)*dt
    centre=1.2e-6
    sigma=0.75e-6
    wavelet=np.sin(2*np.pi*frequency*(t-centre))*np.exp(
        -0.5*((t-centre)/sigma)**2
    )
    wavelet[0]=0.0
    amplitudes=np.broadcast_to(
        wavelet[None,None,:]*2.0e9,
        (1,len(source_coords),nt)
    ).copy().astype(np.float32)
    source_locations=torch.as_tensor(source_coords[None,:,:],dtype=torch.long,device=device)
    source_amplitudes=torch.as_tensor(amplitudes,dtype=dtype,device=device)
    receiver_locations=torch.as_tensor(receiver_coords[None,:,:],dtype=torch.long,device=device)

    def run(two_layer: bool):
        rho=np.full((nz,ny,nx),rho1,dtype=np.float32)
        lamb=np.full_like(rho,lam1)
        mu=np.full_like(rho,mu1)
        if two_layer:
            rho[:,:,interface_x:]=rho2
            lamb[:,:,interface_x:]=lam2
            mu[:,:,interface_x:]=mu2
        buoyancy=1.0/rho
        lamb_t=torch.as_tensor(lamb,device=device)
        mu_t=torch.as_tensor(mu,device=device)
        buoyancy_t=torch.as_tensor(buoyancy,device=device)
        with torch.no_grad():
            out=deepwave.elastic(
                lamb_t,mu_t,buoyancy_t,dx,dt,
                sources={"x":(source_amplitudes,source_locations)},
                receivers={"x":receiver_locations},
                accuracy=accuracy,
                pml_width=pml_width,
                pml_freq=frequency,
                backend="auto",
                check_output_finite=True,
            )
        traces=out.receiver_amplitudes_x.detach().cpu().numpy()[0]
        run_info={
            "step_ratio":int(out.info.step_ratio),
            "internal_dt_s":float(out.info.internal_dt),
            "max_vel_m_s":float(out.info.max_vel),
            "pml_freq_hz":float(out.info.pml_freq),
        }
        return traces,run_info

    homogeneous,info=run(False)
    layered,_=run(True)
    time=np.arange(nt)*dt
    cp1=np.sqrt((lam1+2*mu1)/rho1)
    cp2=np.sqrt((lam2+2*mu2)/rho2)
    z1,z2=rho1*cp1,rho2*cp2
    analytic_r=(z1-z2)/(z1+z2)
    analytic_t=2*z1/(z1+z2)
    tx=(interface_x-source_x)*dx/cp1
    t_inc=(receiver_left_x-source_x)*dx/cp1+centre
    t_ref=2*tx-(receiver_left_x-source_x)*dx/cp1+centre
    t_trans=tx+(receiver_right_x-interface_x)*dx/cp2+centre
    t_direct=(receiver_right_x-source_x)*dx/cp1+centre

    def peak(trace,at,width=1.0e-6):
        mask=np.abs(time-at)<=width
        if not np.any(mask):
            return 0.0
        return float(np.max(np.abs(trace[mask])))

    incident=peak(homogeneous[0],t_inc)
    reflection_trace=layered[0]-homogeneous[0]
    reflected=peak(reflection_trace,t_ref)
    transmitted=peak(layered[1],t_trans)
    direct=peak(homogeneous[1],t_direct)
    measured_r=reflected/(incident+1e-30)
    measured_t=transmitted/(direct+1e-30)

    outdir=Path(output_dir)
    outdir.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame({
        "time_us":time*1e6,
        "homogeneous_left_vx":homogeneous[0],
        "two_layer_left_vx":layered[0],
        "reflected_component_vx":reflection_trace,
        "homogeneous_right_vx":homogeneous[1],
        "two_layer_right_vx":layered[1],
    })
    df.to_csv(outdir/"deepwave_interface_receiver_traces.csv",index=False)
    result={
        "evidence_type":"synthetic 3-D external-reference elastic FDTD comparison",
        "external_solver":"Deepwave elastic()",
        "external_solver_version":getattr(deepwave,"__version__","unknown"),
        "torch_version":torch.__version__,
        "grid_order":"[z,y,x]",
        "grid_shape":[nz,ny,nx],
        "grid_spacing_mm":dx_mm,
        "time_step_ns":dt_ns,
        "time_steps":nt,
        "finite_difference_accuracy":accuracy,
        "pml_width_cells":pml_width,
        "source_description":"15-by-15 planar x-force array, normal-incidence narrow-band packet",
        "source_grid_index_zyx":[source_depth,cy,source_x],
        "interface_x_index":interface_x,
        "receiver_indices_zyx":receiver_coords.tolist(),
        "material_1":{"rho_kg_m3":rho1,"lambda_gpa":lam1/1e9,"mu_gpa":mu1/1e9,"cp_m_s":cp1},
        "material_2":{"rho_kg_m3":rho2,"lambda_gpa":lam2/1e9,"mu_gpa":mu2/1e9,"cp_m_s":cp2},
        "run_info":info,
        "arrival_windows_us":{
            "incident":t_inc*1e6,"reflected":t_ref*1e6,
            "transmitted":t_trans*1e6,"homogeneous_direct":t_direct*1e6,
        },
        "measured_abs_particle_velocity_reflection":float(measured_r),
        "measured_abs_particle_velocity_transmission":float(measured_t),
        "analytic_abs_particle_velocity_reflection":float(abs(analytic_r)),
        "analytic_particle_velocity_transmission":float(analytic_t),
        "absolute_reflection_error":float(abs(measured_r-abs(analytic_r))),
        "absolute_transmission_error":float(abs(measured_t-analytic_t)),
        "incident_peak_velocity":incident,
        "reflected_peak_velocity":reflected,
        "transmitted_peak_velocity":transmitted,
        "limitations":[
            "Synthetic two-material planar interface only; not a dental milling geometry.",
            "Deepwave is an independent open-source solver, but this study is a numerical cross-check, not a physical experiment.",
            "The model uses isotropic linear elasticity and literature reference material values.",
            "A planar point-array source approximates a normal-incidence packet; finite aperture and time-window effects remain.",
            "The current external run tests P-wave normal incidence. Oblique P-SV conversion and free-surface cases should be added as a separate benchmark.",
            "The solver is not calibrated to the exact dental blank, fixture, sensor, couplant or AE source."
        ],
    }
    (outdir/"deepwave_reference_results.json").write_text(
        json.dumps(result,indent=2),encoding="utf-8"
    )
    return result


def run_deepwave_free_surface_reference(
    output_dir="deepwave_reference",
    dx_mm: float=0.5,
    nt: int=1400,
    dt_ns: float=10.0,
    accuracy: int=4,
    pml_width: int=8,
) -> dict:
    """Run an SH packet reflection from Deepwave's vacuum-cell traction-free surface."""
    try:
        import torch
        import deepwave
    except ImportError as exc:
        raise RuntimeError("Free-surface comparison requires CPU PyTorch and Deepwave.") from exc

    torch.set_num_threads(max(1,min(4,torch.get_num_threads())))
    device=torch.device("cpu")
    dx=dx_mm*1e-3
    dt=dt_ns*1e-9
    nz=48
    ny=48
    nx=48
    surface_z=4  # solid begins at this z index; z<surface_z is vacuum
    source_z=27
    receiver_z=15
    cy,cx=ny//2,nx//2
    rho1,lam1,mu1=_materials()[0]
    frequency=350e3
    centre=1.2e-6
    sigma=0.75e-6
    t=np.arange(nt)*dt
    wavelet=np.sin(2*np.pi*frequency*(t-centre))*np.exp(
        -0.5*((t-centre)/sigma)**2
    )
    wavelet[0]=0.0
    # A finite 15x15 force aperture emits an approximately vertical SH packet.
    # A larger 31x31 aperture reduces finite-aperture diffraction at the receiver.
    source_coords=np.asarray(
        [[source_z,y,x] for y in range(cy-15,cy+16)
         for x in range(cx-15,cx+16)],dtype=np.int64
    )
    receiver_coords=np.asarray([[[receiver_z,cy,cx]]],dtype=np.int64)
    amp=np.broadcast_to(
        wavelet[None,None,:]*2e9,(1,len(source_coords),nt)
    ).astype(np.float32).copy()
    source_locations=torch.as_tensor(source_coords[None,:,:],dtype=torch.long,device=device)
    source_amplitudes=torch.as_tensor(amp,dtype=torch.float32,device=device)
    receiver_locations=torch.as_tensor(receiver_coords,dtype=torch.long,device=device)

    rho=np.full((nz,ny,nx),rho1,dtype=np.float32)
    lamb=np.full_like(rho,lam1)
    mu=np.full_like(rho,mu1)
    rho[:surface_z,:,:]=0.0
    lamb[:surface_z,:,:]=0.0
    mu[:surface_z,:,:]=0.0
    buoyancy=np.zeros_like(rho)
    solid=rho>0
    buoyancy[solid]=1.0/rho[solid]
    with torch.no_grad():
        out=deepwave.elastic(
            torch.as_tensor(lamb,device=device),
            torch.as_tensor(mu,device=device),
            torch.as_tensor(buoyancy,device=device),
            dx,dt,
            sources={"x":(source_amplitudes,source_locations)},
            receivers={"x":receiver_locations},
            accuracy=accuracy,
            pml_width=[0,pml_width,pml_width,pml_width,pml_width,pml_width],
            boundary=["rigid","pml","pml","pml","pml","pml"],
            pml_freq=frequency,
            surface_method="ivm",
            backend="auto",
            check_output_finite=True,
        )
    trace=out.receiver_amplitudes_x.detach().cpu().numpy()[0,0]
    time=np.arange(nt)*dt
    cs1=np.sqrt(mu1/rho1)
    t_inc=(source_z-receiver_z)*dx/cs1+centre
    t_ref=(source_z+receiver_z-2*surface_z)*dx/cs1+centre

    def peak(at,width=1.0e-6):
        mask=np.abs(time-at)<=width
        if not np.any(mask):
            return 0.0
        return float(np.max(np.abs(trace[mask])))

    incident=peak(t_inc)
    reflected=peak(t_ref)
    result={
        "evidence_type":"synthetic external Deepwave SH traction-free reflection",
        "external_solver":"Deepwave elastic()",
        "external_solver_version":getattr(deepwave,"__version__","unknown"),
        "grid_order":"[z,y,x]",
        "grid_shape":[nz,ny,nx],
        "grid_spacing_mm":dx_mm,
        "time_step_ns":dt_ns,
        "time_steps":nt,
        "accuracy":accuracy,
        "pml_width_cells":[0,pml_width,pml_width,pml_width,pml_width,pml_width],
        "surface_method":"improved vacuum method",
        "surface_solid_start_index_z":surface_z,
        "source_index_zyx":[source_z,cy,cx],
        "receiver_index_zyx":[receiver_z,cy,cx],
        "material":{"rho_kg_m3":rho1,"lambda_gpa":lam1/1e9,"mu_gpa":mu1/1e9,"cs_m_s":cs1},
        "incident_arrival_us":t_inc*1e6,
        "reflected_arrival_us":t_ref*1e6,
        "measured_abs_SH_velocity_reflection":float(reflected/(incident+1e-30)),
        "ideal_abs_SH_velocity_reflection":1.0,
        "absolute_reflection_error_from_ideal":float(abs(reflected/(incident+1e-30)-1.0)),
        "incident_peak_velocity":incident,
        "reflected_peak_velocity":reflected,
        "limitations":[
            "Flat free surface in a homogeneous isotropic medium, not a milled/curved cavity.",
            "SH packet is generated by a finite planar force aperture.",
            "Synthetic numerical cross-check only; no physical zirconia or AE sensors.",
        ],
    }
    outdir=Path(output_dir)
    outdir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"time_us":time*1e6,"receiver_vx":trace}).to_csv(
        outdir/"deepwave_free_surface_SH_trace.csv",index=False
    )
    (outdir/"deepwave_free_surface_SH_results.json").write_text(
        json.dumps(result,indent=2),encoding="utf-8"
    )
    return result


def run_deepwave_reference_suite(output_dir="deepwave_reference", **kwargs) -> dict:
    """Run both planar-interface and free-surface benchmarks and save a suite summary."""
    outdir=Path(output_dir)
    outdir.mkdir(parents=True,exist_ok=True)
    interface=run_deepwave_interface_reference(outdir,**kwargs)
    surface=run_deepwave_free_surface_reference(outdir,**kwargs)
    matched_homogeneous=compare_staggered_solver_wavefields_with_deepwave(
        outdir/"matched_homogeneous",two_layer_model=False
    )
    matched_interface=compare_staggered_solver_wavefields_with_deepwave(
        outdir/"matched_interface",two_layer_model=True
    )
    milled_slot=run_deepwave_milled_slot_reference(outdir)
    matched_voxel_cavity=compare_voxel_cavity_waveforms_with_deepwave(
        outdir/"matched_voxel_cavity"
    )
    report={
        "evidence_type":"synthetic external full-3D staggered-grid elastic reference suite",
        "third_party_solver":"Deepwave",
        "version":interface["external_solver_version"],
        "normal_incidence_interface":interface,
        "traction_free_SH_surface":surface,
        "milled_slot_free_surface":milled_slot,
        "matched_voxel_cavity_waveform_comparison":matched_voxel_cavity,
        "matched_homogeneous_wavefield_control":matched_homogeneous,
        "matched_two_layer_wavefield_comparison":matched_interface,
        "limitations":[
            "Independent external solver comparison is restricted to the specified planar two-layer and flat-surface cases.",
            "The matched voxel-cavity comparison covers one idealised open rectangular slot; measured toolpaths, curved/topographic cavities and crack-source fracture physics remain unvalidated.",
            "The reference material is isotropic Y-TZP literature baseline, not a measured specimen.",
            "All outputs are synthetic numerical results, not physical validation.",
        ],
    }
    (outdir/"deepwave_reference_suite.json").write_text(
        json.dumps(report,indent=2),encoding="utf-8"
    )
    return report



def align_inrepo_staggered_state_to_deepwave(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Re-index all staggered components from the local origin to Deepwave's.

    Arrays use [z,y,x] order. The local scheme places each velocity component
    on the negative face of its corresponding cell, while Deepwave places it
    on the positive face relative to its normal-stress node origin. Therefore
    vx, vy and vz shift by one index along x, y and z respectively; each shear
    stress shifts along both axes on which it is face-staggered. Unused final
    edge planes are zero-filled rather than periodically wrapped.
    """
    mapped={name:np.asarray(value).copy() for name,value in state.items()}
    face_axes={
        "vx_0":(2,),
        "vy_0":(1,),
        "vz_0":(0,),
        "sigmaxy_0":(2,1),
        "sigmaxz_0":(2,0),
        "sigmayz_0":(1,0),
    }
    for name,axes in face_axes.items():
        if name not in mapped:
            continue
        field=mapped[name]
        if field.ndim!=3:
            raise ValueError(f"{name} must be a 3-D [z,y,x] array")
        aligned=field
        for axis in axes:
            shifted=np.zeros_like(aligned)
            dst=[slice(None)]*3
            src=[slice(None)]*3
            dst[axis]=slice(None,-1)
            src[axis]=slice(1,None)
            shifted[tuple(dst)]=aligned[tuple(src)]
            aligned=shifted
        mapped[name]=aligned
    return mapped


def staggered_receiver_index_to_deepwave(
    mode: str,
    receiver_index_zyx: tuple[int,int,int],
) -> tuple[int,int,int]:
    """Convert a local receiver index to Deepwave's component-staggered index."""
    if mode not in {"P","SV","SH"}:
        raise ValueError("mode must be P (vx), SV (vz), or SH (vy)")
    z,y,x=receiver_index_zyx
    if min(z,y,x)<1:
        raise ValueError("Receiver index must be at least one cell from the lower grid edge")
    if mode=="P":  # vx is shifted along x
        return z,y,x-1
    if mode=="SH":  # vy is shifted along y
        return z,y-1,x
    # vz is shifted along z
    return z-1,y,x

def compare_staggered_solver_wavefields_with_deepwave(
    output_dir="deepwave_reference",
    nx: int=128,
    ny: int=16,
    nz: int=16,
    dx_mm: float=0.5,
    steps: int=6400,
    accuracy: int=2,
    two_layer_model: bool=True,
) -> dict:
    """Compare matched initial P/SV wavefields in the in-repo and Deepwave 3-D solvers.

    A homogeneous control (two_layer_model=False) isolates bulk propagation
    from material-interface averaging and scattering differences.
    """
    try:
        import torch
        import deepwave
    except ImportError as exc:
        raise RuntimeError("This matched solver comparison requires PyTorch and Deepwave.") from exc

    from .staggered_elastic_reference import (
        StaggeredConfig3D,StaggeredElasticFDTD3D
    )
    torch.set_num_threads(max(1,min(4,torch.get_num_threads())))
    device=torch.device("cpu")
    dx=dx_mm*1e-3
    m1,m2=_materials()
    rho1,lam1,mu1=m1
    cfg=StaggeredConfig3D(
        shape=(nx,ny,nz),dx_m=dx,density_kg_m3=rho1,
        young_modulus_pa=211e9,poisson_ratio=0.312,cfl_target=0.05
    )
    interface_index=80
    source_x_index=20
    source_x_m=source_x_index*dx
    sigma_x=5*dx
    receiver_indices=[65,95]
    receiver_y,receiver_z=ny//2,nz//2
    frequency=300.0e3
    result_rows=[]

    for mode in ("P","SV"):
        solver=StaggeredElasticFDTD3D(cfg)
        if two_layer_model:
            solver.set_two_layer_x(interface_index,m1,m2)
        initial=solver.initialize_plane_wave_packet(
            mode,frequency,source_x_m,sigma_x,kz_mode=0,amplitude_m=1.0e-9
        )
        # Preserve the exact staggered initial state and transpose [x,y,z] -> [z,y,x].
        initial_state={
            "vx_0":solver.vx.transpose(2,1,0).copy(),
            "vy_0":solver.vy.transpose(2,1,0).copy(),
            "vz_0":solver.vz.transpose(2,1,0).copy(),
            "sigmaxx_0":solver.sxx.transpose(2,1,0).copy(),
            "sigmayy_0":solver.syy.transpose(2,1,0).copy(),
            "sigmazz_0":solver.szz.transpose(2,1,0).copy(),
            "sigmaxy_0":solver.sxy.transpose(2,1,0).copy(),
            "sigmaxz_0":solver.sxz.transpose(2,1,0).copy(),
            "sigmayz_0":solver.syz.transpose(2,1,0).copy(),
        }
        initial_state=align_inrepo_staggered_state_to_deepwave(initial_state)
        material_lam=solver.lam.transpose(2,1,0).copy()
        material_mu=solver.mu.transpose(2,1,0).copy()
        material_buoyancy=(1.0/solver.rho).transpose(2,1,0).copy()
        tensor_state={
            name:torch.as_tensor(value[None,:,:,:],dtype=torch.float32,device=device)
            for name,value in initial_state.items()
        }
        lamb_t=torch.as_tensor(material_lam,dtype=torch.float32,device=device)
        mu_t=torch.as_tensor(material_mu,dtype=torch.float32,device=device)
        buoyancy_t=torch.as_tensor(material_buoyancy,dtype=torch.float32,device=device)
        # The receiver's component determines which coordinate is staggered:
        # vx shifts along x; vz shifts along z.
        deepwave_receiver_indices=[
            staggered_receiver_index_to_deepwave(
                mode,(receiver_z,receiver_y,index)
            )
            for index in receiver_indices
        ]
        coords=np.asarray(deepwave_receiver_indices,dtype=np.int64)
        loc=torch.as_tensor(coords[None,:,:],dtype=torch.long,device=device)
        channel="x" if mode=="P" else "z"
        kwargs={
            f"receiver_locations_{channel}":loc
        }
        with torch.no_grad():
            out=deepwave.elastic(
                lamb_t,mu_t,buoyancy_t,dx,cfg.dt_s,
                initial_state=tensor_state,
                nt=steps+1,
                accuracy=accuracy,
                pml_width=4,
                courant_number=cfg.cfl_target,
                backend="auto",
                check_output_finite=True,
                **kwargs
            )
        deepwave_trace=getattr(out,f"receiver_amplitudes_{channel}").detach().cpu().numpy()[0]
        # Deepwave may internally substep the requested dt. Advance the local
        # solver at that exact internal dt and record once per Deepwave output
        # interval, so both traces share the same effective temporal grid.
        internal_dt=float(out.info.internal_dt)
        step_ratio=int(out.info.step_ratio)
        solver.dt=internal_dt
        solver.actual_cfl=solver.max_cp*solver.dt*np.sqrt(3.0)/solver.dx
        local_trace=np.empty((2,steps),dtype=float)
        output_index=0
        for n in range(steps*step_ratio):
            solver.step()
            if (n+1)%step_ratio==0:
                if mode=="P":
                    field=solver.vx
                else:
                    field=solver.vz
                local_trace[:,output_index]=[
                    field[index,receiver_y,receiver_z] for index in receiver_indices
                ]
                output_index += 1
        if output_index!=steps:
            raise RuntimeError("Local matched trace did not produce the expected output samples")
        # Deepwave includes the supplied initial half-step as its first receiver sample.
        deepwave_aligned=deepwave_trace[:,1:steps+1]
        for j,index in enumerate(receiver_indices):
            a=local_trace[j]
            b=deepwave_aligned[j]
            # Compare only a mode-specific first-arrival window. In particular,
            # an SV packet reaches the receiver later than a P packet; comparing
            # the full record before its arrival would bias the error toward zero.
            v1=cfg.cp_m_s if mode=="P" else cfg.cs_m_s
            v2=(np.sqrt((m2[1]+2*m2[2])/m2[0]) if mode=="P"
                else np.sqrt(m2[2]/m2[0]))
            travel=(
                layered_first_arrival_time_s(source_x_index,index,interface_index,dx,v1,v2)
                if two_layer_model else abs(index-source_x_index)*dx/v1
            )
            centre_sample=int(round(travel/cfg.dt_s))
            half_window=int(round(1.5e-6/cfg.dt_s))
            lo=max(0,centre_sample-half_window)
            hi=min(steps,centre_sample+half_window)
            aw,bw=a[lo:hi],b[lo:hi]
            denom=np.linalg.norm(aw)+1e-30
            relative_l2=float(np.linalg.norm(aw-bw)/denom)
            corr=float(np.corrcoef(aw,bw)[0,1]) if np.std(aw)>0 and np.std(bw)>0 else 0.0
            lag=np.arange(-200,201)
            overlaps=[]
            for shift in lag:
                if shift<0:
                    aa,bb=aw[-shift:],bw[:len(bw)+shift]
                elif shift>0:
                    aa,bb=aw[:len(aw)-shift],bw[shift:]
                else:
                    aa,bb=aw,bw
                overlaps.append(float(np.corrcoef(aa,bb)[0,1]) if len(aa)>5 and np.std(aa)>0 and np.std(bb)>0 else np.nan)
            best_idx=int(np.nanargmax(overlaps))
            best_shift=int(lag[best_idx])
            if best_shift<0:
                best_a,best_b=aw[-best_shift:],bw[:len(bw)+best_shift]
            elif best_shift>0:
                best_a,best_b=aw[:len(aw)-best_shift],bw[best_shift:]
            else:
                best_a,best_b=aw,bw
            best_l2=float(np.linalg.norm(best_a-best_b)/(np.linalg.norm(best_a)+1e-30))
            best_corr=float(overlaps[best_idx])
            same_temporal_step=bool(abs(solver.dt-float(out.info.internal_dt)) <= 1e-15)
            match_status=(
                "good_trace_agreement"
                if same_temporal_step and best_corr>=0.90 and best_l2<=0.30
                else "mismatch_requires_staggering_time_or_operator_review"
            )
            result_rows.append({
                "mode":mode,
                "match_status":match_status,
                "receiver_x_index":index,
                "receiver_x_mm":index*dx_mm,
                "expected_first_arrival_us":travel*1e6,
                "comparison_window_start_us":lo*cfg.dt_s*1e6,
                "comparison_window_end_us":hi*cfg.dt_s*1e6,
                "relative_l2_error_first_arrival_window":relative_l2,
                "correlation_first_arrival_window":corr,
                "best_integer_lag_samples":best_shift,
                "relative_l2_error_best_lag":best_l2,
                "correlation_best_lag":best_corr,
                "deepwave_step_ratio":step_ratio,
                "local_internal_steps_per_output":step_ratio,
                "same_temporal_step_as_inrepo":same_temporal_step,
                "deepwave_internal_dt_ns":float(out.info.internal_dt*1e9),
                "in_repo_internal_dt_ns":float(solver.dt*1e9),
                "requested_output_dt_ns":float(cfg.dt_s*1e9),
                "in_repo_cfl":float(solver.actual_cfl),
                "deepwave_max_vel_m_s":float(out.info.max_vel),
                "mode_initialization":initial,
                "interpretation_warning":"Matched trace comparison is a diagnostic; spatial staggering and time conventions must be reconciled before treating differences as physical-model error.",
            })
        outdir=Path(output_dir)
        outdir.mkdir(parents=True,exist_ok=True)
        pd.DataFrame({
            "time_us":np.arange(steps)*cfg.dt_s*1e6,
            "in_repo_left":local_trace[0],
            "deepwave_left":deepwave_aligned[0],
            "in_repo_right":local_trace[1],
            "deepwave_right":deepwave_aligned[1],
        }).to_csv(
            outdir/f"deepwave_matched_{'interface' if two_layer_model else 'homogeneous'}_{mode.lower()}_traces.csv",
            index=False
        )

    report={
        "evidence_type":"matched initial-wavefield comparison of two independent-in-implementation 3-D staggered elastic solvers",
        "external_solver":"Deepwave elastic() 3-D staggered velocity-stress",
        "external_solver_version":getattr(deepwave,"__version__","unknown"),
        "grid_shape_xyz":[nx,ny,nz],
        "grid_spacing_mm":dx_mm,
        "material_model":"two_layer_planar_interface" if two_layer_model else "homogeneous",
        "interface_index_x":interface_index if two_layer_model else None,
        "source_index_x":source_x_index,
        "receiver_indices_x":receiver_indices,
        "deepwave_receiver_indices_zyx":deepwave_receiver_indices,
        "steps":steps,
        "mode_comparisons":result_rows,
        "overall_wavefield_match_status":(
            "agreement_on_all_compared_receivers" if all(
                row["match_status"]=="good_trace_agreement" for row in result_rows
            ) else "NOT_VALIDATED: one_or_more_matched_receivers_show_material_disagreement"
        ),
        "interpretation_limitations":[
            "The external solver receives the same discretely initialized wavefield and same material arrays as the in-repository staggered solver.",
            "Deepwave uses 4-cell PML boundaries while the in-repository solver has periodic boundaries; the chosen receivers are away from x-PML and the wavefield is uniform across y/z.",
            "Deepwave may internally substep its requested output interval; the local solver is advanced at Deepwave's reported internal_dt and downsampled at the same step_ratio before trace comparison.",
            "The current local solver is second-order in space; Deepwave is called with second-order accuracy for closer stencil matching.",
            "The receiver traces use a staggered half-time convention; the initial Deepwave sample is removed before comparison.",
            "This tests matched linear elastic propagation for normal-incidence P and SV waves across a planar two-material interface, not irregular milled boundaries or crack-source radiation.",
            "No physical specimen or sensor measurements are involved."
        ],
    }
    outdir=Path(output_dir)
    (outdir/"deepwave_matched_wavefield_comparison.json").write_text(
        json.dumps(report,indent=2),encoding="utf-8"
    )
    pd.DataFrame(result_rows).to_csv(outdir/"deepwave_matched_wavefield_metrics.csv",index=False)
    return report


def run_deepwave_milled_slot_reference(
    output_dir="deepwave_reference",
    dx_mm: float=0.5,
    nt: int=1400,
    dt_ns: float=10.0,
    accuracy: int=4,
    pml_width: int=8,
) -> dict:
    """Compare flat and finite-width vacuum-slot surfaces in external 3-D Deepwave."""
    try:
        import torch
        import deepwave
    except ImportError as exc:
        raise RuntimeError("Milled-slot reference requires PyTorch and Deepwave.") from exc

    torch.set_num_threads(max(1,min(4,torch.get_num_threads())))
    device=torch.device("cpu")
    dx=dx_mm*1e-3
    dt=dt_ns*1e-9
    nz,ny,nx=64,48,128
    cy=ny//2
    top_surface=6
    notch_x0,notch_x1=55,77
    notch_y0,notch_y1=cy-12,cy+12
    notch_z1=26
    source_x,source_z=25,18
    source_y=range(cy-7,cy+8)
    receiver_indices={
        "upstream":[source_z,cy,42],
        "downstream":[source_z,cy,105],
        "below_slot":[32,cy,(notch_x0+notch_x1)//2],
        "lateral_bypass":[source_z,cy+14,(notch_x0+notch_x1)//2],
    }
    m1,_=_materials()
    rho1,lam1,mu1=m1
    frequency=300e3
    centre=1.2e-6
    sigma=0.75e-6
    t=np.arange(nt)*dt
    wavelet=np.sin(2*np.pi*frequency*(t-centre))*np.exp(
        -0.5*((t-centre)/sigma)**2
    )
    wavelet[0]=0.0
    src=np.asarray([[source_z,y,source_x] for y in source_y],dtype=np.int64)
    src_loc=torch.as_tensor(src[None,:,:],dtype=torch.long,device=device)
    src_amp=torch.as_tensor(
        np.broadcast_to(wavelet[None,None,:]*2.0e9,(1,len(src),nt)).copy(),
        dtype=torch.float32,device=device
    )
    rec=np.asarray(list(receiver_indices.values()),dtype=np.int64)
    rec_loc=torch.as_tensor(rec[None,:,:],dtype=torch.long,device=device)

    def run(with_slot: bool):
        rho=np.full((nz,ny,nx),rho1,dtype=np.float32)
        lamb=np.full_like(rho,lam1)
        mu=np.full_like(rho,mu1)
        # Flat stress-free top surface.
        rho[:top_surface,:,:]=0.0
        lamb[:top_surface,:,:]=0.0
        mu[:top_surface,:,:]=0.0
        # Finite-width, finite-length, finite-depth vacuum slot: a simple
        # rectangular milling cut with free top, side and floor surfaces.
        if with_slot:
            rho[top_surface:notch_z1,notch_y0:notch_y1,notch_x0:notch_x1]=0.0
            lamb[top_surface:notch_z1,notch_y0:notch_y1,notch_x0:notch_x1]=0.0
            mu[top_surface:notch_z1,notch_y0:notch_y1,notch_x0:notch_x1]=0.0
        buoyancy=np.zeros_like(rho)
        solid=rho>0
        buoyancy[solid]=1.0/rho[solid]
        with torch.no_grad():
            out=deepwave.elastic(
                torch.as_tensor(lamb,device=device),
                torch.as_tensor(mu,device=device),
                torch.as_tensor(buoyancy,device=device),
                dx,dt,
                sources={"x":(src_amp,src_loc)},
                receivers={"x":rec_loc,"z":rec_loc},
                accuracy=accuracy,
                pml_width=[0,pml_width,pml_width,pml_width,pml_width,pml_width],
                boundary=["rigid","pml","pml","pml","pml","pml"],
                pml_freq=frequency,
                surface_method="ivm",
                backend="auto",
                check_output_finite=True,
            )
        vx=out.receiver_amplitudes_x.detach().cpu().numpy()[0]
        vz=out.receiver_amplitudes_z.detach().cpu().numpy()[0]
        info={
            "step_ratio":int(out.info.step_ratio),
            "internal_dt_ns":float(out.info.internal_dt*1e9),
            "max_vel_m_s":float(out.info.max_vel),
        }
        return vx,vz,info

    flat_x,flat_z,info=run(False)
    slot_x,slot_z,_=run(True)
    time=np.arange(nt)*dt
    rows=[]
    traces={"time_us":time*1e6}
    for comp,base,slot in (
        ("vx",flat_x,slot_x),
        ("vz",flat_z,slot_z),
    ):
        for i,name in enumerate(receiver_indices):
            a,b=base[i],slot[i]
            peak_flat=float(np.max(np.abs(a)))
            peak_slot=float(np.max(np.abs(b)))
            ratio=peak_slot/(peak_flat+1e-30)
            lag=int(np.argmax(np.abs(b))-np.argmax(np.abs(a)))
            rows.append({
                "component":comp,
                "receiver":name,
                "receiver_index_zyx":receiver_indices[name],
                "flat_peak_velocity":peak_flat,
                "slot_peak_velocity":peak_slot,
                "slot_to_flat_peak_ratio":ratio,
                "peak_sample_lag_slot_minus_flat":lag,
                "finite_flat_trace":bool(np.isfinite(a).all()),
                "finite_slot_trace":bool(np.isfinite(b).all()),
            })
            traces[f"flat_{comp}_{name}"]=a
            traces[f"slot_{comp}_{name}"]=b

    outdir=Path(output_dir)
    outdir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(traces).to_csv(outdir/"deepwave_milled_slot_receiver_traces.csv",index=False)
    report={
        "evidence_type":"synthetic external 3-D elastic FDTD comparison for an idealised milled slot",
        "external_solver":"Deepwave elastic()",
        "external_solver_version":getattr(deepwave,"__version__","unknown"),
        "grid_order":"[z,y,x]",
        "grid_shape":[nz,ny,nx],
        "grid_spacing_mm":dx_mm,
        "time_step_ns":dt_ns,
        "time_steps":nt,
        "accuracy":accuracy,
        "pml_width_cells":[0,pml_width,pml_width,pml_width,pml_width,pml_width],
        "surface_method":"improved vacuum method",
        "flat_top_vacuum_depth_cells":top_surface,
        "milled_slot":{
            "x_indices":[notch_x0,notch_x1],
            "y_indices":[notch_y0,notch_y1],
            "z_indices":[top_surface,notch_z1],
            "width_mm":(notch_y1-notch_y0)*dx_mm,
            "length_mm":(notch_x1-notch_x0)*dx_mm,
            "depth_mm":(notch_z1-top_surface)*dx_mm,
            "boundary_model":"zero lambda, zero mu and zero buoyancy (vacuum sentinel)",
        },
        "source_index_zyx":[source_z,cy,source_x],
        "receivers":receiver_indices,
        "run_info":info,
        "receiver_comparisons":rows,
        "all_traces_finite":all(row["finite_flat_trace"] and row["finite_slot_trace"] for row in rows),
        "limitations":[
            "The notch is a rectangular finite-width slot, not a measured dental toolpath or curved 3-D milled cavity.",
            "The comparison is performed in Deepwave only; the in-repository staggered solver does not yet implement arbitrary internal vacuum/free-surface boundaries.",
            "Peak-amplitude ratios demonstrate geometry sensitivity but are not analytical traction residuals or a physical crack-detection metric.",
            "The material is isotropic reference Y-TZP with no calibrated specimen or fixture.",
            "All outputs are synthetic numerical results."
        ],
    }
    (outdir/"deepwave_milled_slot_results.json").write_text(
        json.dumps(report,indent=2),encoding="utf-8"
    )
    pd.DataFrame(rows).to_csv(outdir/"deepwave_milled_slot_metrics.csv",index=False)
    return report


def compare_voxel_cavity_waveforms_with_deepwave(
    output_dir="deepwave_reference/matched_voxel_cavity",
    nx: int = 128,
    ny: int = 48,
    nz: int = 64,
    dx_mm: float = 0.5,
    steps: int = 1400,
    frequency_hz: float = 300.0e3,
    cfl_target: float = 0.25,
    pml_width: int = 0,
    junction_closure_sweeps: int = 8,
) -> dict:
    """Compare all three velocity components for a rank-aware voxel cavity.

    Both solvers receive the same nine-component initial staggered wavefield,
    material fields, cavity mask and receiver coordinates. The local solver
    uses its periodic array closure behind a six-cell zero-field vacuum buffer;
    Deepwave uses a zero-width outer elastic guard behind the same vacuum
    buffer. The active elastic stock is isolated from both outer faces by the
    non-propagating vacuum shell. This is boundary-isolated, not a claim that
    the solvers use identical guard-cell algorithms.
    """
    try:
        import torch
        import deepwave
    except ImportError as exc:
        raise RuntimeError(
            "The matched voxel-cavity comparison requires PyTorch and Deepwave."
        ) from exc

    from .staggered_elastic_reference import (
        StaggeredConfig3D,
        StaggeredElasticFDTD3D,
    )

    if nx < 100 or ny < 40 or nz < 48:
        raise ValueError("The matched voxel-cavity grid is too small for its fixed geometry")
    if steps < 100 or not (0 < cfl_target < 0.5):
        raise ValueError("Invalid step count or CFL target")
    if pml_width != 0:
        raise ValueError(
            "This boundary-isolated comparison requires pml_width=0; "
            "the local reference uses a periodic array behind the shared vacuum buffer."
        )
    if junction_closure_sweeps < 1:
        raise ValueError("junction_closure_sweeps must be positive")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cpu")
    dx = dx_mm * 1e-3
    cfg = StaggeredConfig3D(
        shape=(nx, ny, nz),
        dx_m=dx,
        density_kg_m3=6030.0,
        young_modulus_pa=211.0e9,
        poisson_ratio=0.312,
        cfl_target=cfl_target,
        rank_aware_junction_closure=True,
        junction_closure_sweeps=junction_closure_sweeps,
        junction_closure_tolerance=1.0e-6,
    )

    # The active stock is surrounded by a six-cell vacuum shell. The open slot
    # meets the top stock surface and has finite x/y extent and a flat floor.
    shell = 6
    solid = np.zeros(cfg.shape, dtype=bool)
    solid[shell:nx-shell, shell:ny-shell, shell:nz-shell] = True
    slot_x = (55, 77)
    slot_y = (12, 36)
    slot_z = (6, 26)
    solid[slot_x[0]:slot_x[1], slot_y[0]:slot_y[1], slot_z[0]:slot_z[1]] = False

    source_x = 25
    source_y = ny // 2
    source_z = 18
    receiver_points = {
        "upstream": (42, source_y, source_z),
        "downstream": (105, source_y, source_z),
        "below_slot": ((slot_x[0] + slot_x[1]) // 2, source_y, 32),
        "lateral_bypass": ((slot_x[0] + slot_x[1]) // 2, slot_y[1] + 2, source_z),
    }
    solver = StaggeredElasticFDTD3D(cfg)
    solver.set_solid_mask(solid)
    init = solver.initialize_plane_wave_packet(
        "P",
        frequency_hz,
        source_x * dx,
        sigma_x_m=5.0 * dx,
        kz_mode=0,
        amplitude_m=1.0e-9,
    )

    initial_state = {
        "vx_0": solver.vx.transpose(2, 1, 0).copy(),
        "vy_0": solver.vy.transpose(2, 1, 0).copy(),
        "vz_0": solver.vz.transpose(2, 1, 0).copy(),
        "sigmaxx_0": solver.sxx.transpose(2, 1, 0).copy(),
        "sigmayy_0": solver.syy.transpose(2, 1, 0).copy(),
        "sigmazz_0": solver.szz.transpose(2, 1, 0).copy(),
        "sigmaxy_0": solver.sxy.transpose(2, 1, 0).copy(),
        "sigmaxz_0": solver.sxz.transpose(2, 1, 0).copy(),
        "sigmayz_0": solver.syz.transpose(2, 1, 0).copy(),
    }
    initial_state = align_inrepo_staggered_state_to_deepwave(initial_state)

    material_lam = np.where(solid, solver.lam, 0.0).transpose(2, 1, 0).copy()
    material_mu = np.where(solid, solver.mu, 0.0).transpose(2, 1, 0).copy()
    material_buoyancy_xyz = np.zeros(cfg.shape, dtype=float)
    material_buoyancy_xyz[solid] = 1.0 / solver.rho[solid]
    material_buoyancy = material_buoyancy_xyz.transpose(2, 1, 0).copy()

    tensor_state = {
        name: torch.as_tensor(value[None, ...], dtype=torch.float32, device=device)
        for name, value in initial_state.items()
    }
    lamb_t = torch.as_tensor(material_lam, dtype=torch.float32, device=device)
    mu_t = torch.as_tensor(material_mu, dtype=torch.float32, device=device)
    buoyancy_t = torch.as_tensor(material_buoyancy, dtype=torch.float32, device=device)

    points_zyx = [(k, j, i) for i, j, k in receiver_points.values()]
    receiver_locations_x = np.asarray([
        staggered_receiver_index_to_deepwave("P", point)
        for point in points_zyx
    ], dtype=np.int64)
    receiver_locations_y = np.asarray([
        staggered_receiver_index_to_deepwave("SH", point)
        for point in points_zyx
    ], dtype=np.int64)
    receiver_locations_z = np.asarray([
        staggered_receiver_index_to_deepwave("SV", point)
        for point in points_zyx
    ], dtype=np.int64)
    loc_x = torch.as_tensor(
        receiver_locations_x[None, ...], dtype=torch.long, device=device
    )
    loc_y = torch.as_tensor(
        receiver_locations_y[None, ...], dtype=torch.long, device=device
    )
    loc_z = torch.as_tensor(
        receiver_locations_z[None, ...], dtype=torch.long, device=device
    )

    with torch.no_grad():
        out = deepwave.elastic(
            lamb_t,
            mu_t,
            buoyancy_t,
            dx,
            cfg.dt_s,
            initial_state=tensor_state,
            nt=steps + 1,
            accuracy=2,
            pml_width=0,
            courant_number=cfl_target,
            surface_method="ivm",
            backend="auto",
            check_output_finite=True,
            receiver_locations_x=loc_x,
            receiver_locations_y=loc_y,
            receiver_locations_z=loc_z,
        )

    internal_dt = float(out.info.internal_dt)
    step_ratio = int(out.info.step_ratio)
    solver.dt = internal_dt
    solver.actual_cfl = solver.max_cp * solver.dt * np.sqrt(3.0) / solver.dx
    if solver.actual_cfl >= 0.5:
        raise RuntimeError(
            f"Deepwave internal timestep implies an unsafe local CFL of {solver.actual_cfl:.4f}"
        )

    local_x = np.empty((len(receiver_points), steps), dtype=float)
    local_y = np.empty_like(local_x)
    local_z = np.empty_like(local_x)
    output_index = 0
    ordered_points = list(receiver_points.values())
    for n in range(steps * step_ratio):
        solver.step()
        if (n + 1) % step_ratio == 0:
            for receiver_index, (i, j, k) in enumerate(ordered_points):
                local_x[receiver_index, output_index] = solver.vx[i, j, k]
                local_y[receiver_index, output_index] = solver.vy[i, j, k]
                local_z[receiver_index, output_index] = solver.vz[i, j, k]
            output_index += 1
    if output_index != steps:
        raise RuntimeError("Local cavity trace did not produce the expected output samples")

    deepwave_x = (
        out.receiver_amplitudes_x.detach().cpu().numpy()[0, :, 1:steps + 1]
    )
    deepwave_y = (
        out.receiver_amplitudes_y.detach().cpu().numpy()[0, :, 1:steps + 1]
    )
    deepwave_z = (
        out.receiver_amplitudes_z.detach().cpu().numpy()[0, :, 1:steps + 1]
    )
    time_s = np.arange(steps, dtype=float) * cfg.dt_s
    cp = cfg.cp_m_s
    slot_arrival_s = (slot_x[0] - source_x) * dx / cp
    rows = []
    traces = {"time_us": time_s * 1e6}

    def trace_metrics(a: np.ndarray, b: np.ndarray, lo: int, hi: int) -> dict:
        a, b = np.asarray(a[lo:hi]), np.asarray(b[lo:hi])
        relative_l2 = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-30))
        corr = (
            float(np.corrcoef(a, b)[0, 1])
            if len(a) > 5 and np.std(a) > 0 and np.std(b) > 0
            else 0.0
        )
        best_corr = -np.inf
        best_l2 = np.inf
        best_lag = 0
        for shift in range(-50, 51):
            if shift < 0:
                aa, bb = a[-shift:], b[:len(b) + shift]
            elif shift > 0:
                aa, bb = a[:len(a) - shift], b[shift:]
            else:
                aa, bb = a, b
            if len(aa) <= 5 or np.std(aa) == 0 or np.std(bb) == 0:
                continue
            candidate_corr = float(np.corrcoef(aa, bb)[0, 1])
            if np.isfinite(candidate_corr) and candidate_corr > best_corr:
                best_corr = candidate_corr
                best_lag = shift
                best_l2 = float(
                    np.linalg.norm(aa - bb) / (np.linalg.norm(aa) + 1e-30)
                )
        return {
            "relative_l2_error_first_arrival_window": relative_l2,
            "correlation_first_arrival_window": corr,
            "best_integer_lag_samples": int(best_lag),
            "relative_l2_error_best_lag": float(best_l2),
            "correlation_best_lag": float(best_corr if np.isfinite(best_corr) else 0.0),
        }

    point_names = list(receiver_points)
    for component, local, external, receiver_locations in (
        ("vx", local_x, deepwave_x, receiver_locations_x),
        ("vy", local_y, deepwave_y, receiver_locations_y),
        ("vz", local_z, deepwave_z, receiver_locations_z),
    ):
        for j, name in enumerate(point_names):
            i, _, _ = receiver_points[name]
            if component == "vx":
                centre_time = abs(i - source_x) * dx / cp
                half_window_s = 1.5e-6
            else:
                # Out-of-plane and vertical channels are measured in the
                # cavity-scattered arrival window, not the zero-input window.
                centre_time = slot_arrival_s + 1.2e-6
                half_window_s = 2.0e-6
            lo = max(0, int(np.floor((centre_time - half_window_s) / cfg.dt_s)))
            hi = min(steps, int(np.ceil((centre_time + half_window_s) / cfg.dt_s)))
            metrics = trace_metrics(local[j], external[j], lo, hi)
            best_l2 = metrics["relative_l2_error_best_lag"]
            best_corr = metrics["correlation_best_lag"]
            low_signal = (
                float(np.max(np.abs(local[j]))) < 1e-10
                and float(np.max(np.abs(external[j]))) < 1e-10
            )
            status = (
                "low_signal_in_both_solvers" if low_signal else
                "good_trace_agreement"
                if abs(step_ratio * internal_dt - cfg.dt_s) < 1e-12
                and best_corr >= 0.90
                and best_l2 <= 0.30
                else "mismatch_requires_boundary_or_staggering_review"
            )
            row = {
                "component": component,
                "receiver": name,
                "receiver_index_xyz": list(receiver_points[name]),
                "receiver_index_zyx_deepwave": [
                    int(value) for value in receiver_locations[j]
                ],
                "first_arrival_gate_start_us": lo * cfg.dt_s * 1e6,
                "first_arrival_gate_end_us": hi * cfg.dt_s * 1e6,
                "same_temporal_step": bool(
                    abs(step_ratio * internal_dt - cfg.dt_s) < 1e-12
                ),
                "finite_local_trace": bool(np.isfinite(local[j]).all()),
                "finite_deepwave_trace": bool(np.isfinite(external[j]).all()),
                **metrics,
                "match_status": status,
            }
            rows.append(row)
            traces[f"local_{component}_{name}"] = local[j]
            traces[f"deepwave_{component}_{name}"] = external[j]

    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(traces).to_csv(
        outdir / "deepwave_matched_voxel_cavity_receiver_traces.csv",
        index=False,
    )
    pd.DataFrame(rows).to_csv(
        outdir / "deepwave_matched_voxel_cavity_metrics.csv",
        index=False,
    )
    result = {
        "evidence_type": "synthetic matched-initial-wavefield comparison for a voxelised 3-D elastic cavity",
        "external_solver": "Deepwave elastic()",
        "external_solver_version": getattr(deepwave, "__version__", "unknown"),
        "grid_order_local": "[x,y,z]",
        "grid_order_deepwave": "[z,y,x]",
        "grid_shape_xyz": [nx, ny, nz],
        "grid_spacing_mm": dx_mm,
        "time_steps": steps,
        "requested_output_dt_ns": float(cfg.dt_s * 1e9),
        "deepwave_internal_dt_ns": float(internal_dt * 1e9),
        "deepwave_step_ratio": step_ratio,
        "local_cfl_after_timestep_match": float(solver.actual_cfl),
        "accuracy": 2,
        "pml_width_cells": 0,
        "outer_boundary_treatment": (
            "six-cell zero-stiffness/zero-buoyancy vacuum buffer isolates the active stock; "
            "local periodic array edge and Deepwave zero-width elastic guard are different "
            "outer algorithms, but neither should couple to the stock through the vacuum shell"
        ),
        "surface_method": "improved vacuum method",
        "material_model": "homogeneous isotropic Y-TZP baseline; zero lambda, mu and buoyancy in void cells",
        "outer_vacuum_shell_cells": shell,
        "slot_indices_xyz": {
            "x": list(slot_x), "y": list(slot_y), "z": list(slot_z)
        },
        "source_index_xyz": [source_x, source_y, source_z],
        "receiver_indices_xyz": {
            name: list(point) for name, point in receiver_points.items()
        },
        "initial_wavefield": "all nine staggered velocity/stress components transferred from the local solver after coordinate re-indexing",
        "receiver_components": ["vx", "vy", "vz"],
        "rank_aware_junction_closure": {
            "enabled": True,
            "max_sweeps_per_step": junction_closure_sweeps,
            "tolerance": 1.0e-6,
            "last_step_diagnostics": getattr(solver, "last_junction_diagnostics", {}),
        },
        "receiver_comparisons": rows,
        "overall_waveform_match_status": (
            "agreement_on_all_cavity_receivers"
            if all(row["match_status"] in {"good_trace_agreement", "low_signal_in_both_solvers"} for row in rows)
            else "NOT_VALIDATED: one_or_more_cavity_receivers_show_material_disagreement"
        ),
        "all_traces_finite": all(
            row["finite_local_trace"] and row["finite_deepwave_trace"] for row in rows
        ),
        "interpretation_limitations": [
            "The voxel cavity is a synthetic open rectangular slot, not a measured dental toolpath or a curved milled surface.",
            "Deepwave uses a vacuum-cell improved-free-surface treatment; the local solver uses explicit solid masks, odd normal-stress ghost extension, traction-free shear-edge masks and the optional rank-aware edge/corner projector.",
            "Both solvers use the same six-cell zero-stiffness/zero-buoyancy buffer around the stock. Deepwave is run with pml_width=0 because its elastic propagator does not support periodic guard faces; its zero-width outer guard differs from the local periodic edge, so boundary isolation is inferred from the vacuum buffer rather than described as identical guard fills.",
            "Receiver agreement is a numerical cross-check only; it does not validate fracture-source radiation, anisotropic zirconia, grain boundaries, sensor coupling or actual milling.",
            "No physical specimens or measured sensor data are used.",
        ],
    }
    (outdir / "deepwave_matched_voxel_cavity_comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
