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
    matched_finite_slot=compare_staggered_solver_finite_slot_with_deepwave(
        outdir/"matched_finite_slot"
    )
    report={
        "evidence_type":"synthetic external full-3D staggered-grid elastic reference suite",
        "third_party_solver":"Deepwave",
        "version":interface["external_solver_version"],
        "normal_incidence_interface":interface,
        "traction_free_SH_surface":surface,
        "milled_slot_free_surface":milled_slot,
        "matched_finite_slot_wavefield_comparison":matched_finite_slot,
        "matched_homogeneous_wavefield_control":matched_homogeneous,
        "matched_two_layer_wavefield_comparison":matched_interface,
        "limitations":[
            "Independent external solver comparisons include planar interfaces, a flat free surface, and a finite rectangular voxel cavity; they do not cover curved toolpath geometry or physical fracture sources.",
            "No external-model comparison for irregular dental milling geometry or crack-source fracture physics has yet been performed.",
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
    if mode not in {"P","SV"}:
        raise ValueError("mode must be P or SV")
    z,y,x=receiver_index_zyx
    if min(z,y,x)<1:
        raise ValueError("Receiver index must be at least one cell from the lower grid edge")
    if mode=="P":  # vx is shifted along x
        return z,y,x-1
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


def compare_staggered_solver_finite_slot_with_deepwave(
    output_dir="deepwave_reference",
    dx_mm: float=0.5,
    steps: int=500,
    dt_ns: float=10.0,
    accuracy: int=2,
    pml_width: int=8,
) -> dict:
    """Compare matched initial P-packet receiver traces across a finite 3-D voxel cavity.

    The finite cavity exercises intersecting free faces, edges and corners in
    all three dimensions. The local model is periodic; the comparison horizon
    is chosen to keep outer-boundary returns away from the receivers.
    """
    try:
        import torch
        import deepwave
    except ImportError as exc:
        raise RuntimeError(
            "Finite-cavity external comparison requires CPU PyTorch and Deepwave."
        ) from exc

    from .staggered_elastic_reference import (
        StaggeredConfig3D, StaggeredElasticFDTD3D
    )

    if steps < 200 or dx_mm <= 0 or dt_ns <= 0 or accuracy not in (2, 4, 6, 8):
        raise ValueError("Invalid voxel-slot comparison settings")
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cpu")
    dx = dx_mm * 1e-3
    dt = dt_ns * 1e-9

    # Local arrays use [x,y,z]; Deepwave arrays use [z,y,x].
    nx, ny, nz = 112, 72, 72
    slot_x0, slot_x1 = 42, 54
    slot_y0, slot_y1 = 24, 48
    slot_z0, slot_z1 = 28, 44
    source_x = 20
    receiver_indices_x = [36, 67]
    cy, cz = ny // 2, nz // 2
    frequency = 300.0e3
    source_sigma = 2.5e-3

    rho1, lam1, mu1 = _materials()[0]
    cfg = StaggeredConfig3D(
        shape=(nx, ny, nz),
        dx_m=dx,
        density_kg_m3=rho1,
        young_modulus_pa=211.0e9,
        poisson_ratio=0.312,
        cfl_target=0.25,
    )
    local = StaggeredElasticFDTD3D(cfg)
    solid = np.ones(cfg.shape, dtype=bool)
    solid[slot_x0:slot_x1, slot_y0:slot_y1, slot_z0:slot_z1] = False
    local.set_solid_mask(solid)
    init = local.initialize_plane_wave_packet(
        "P",
        frequency,
        source_x * dx,
        source_sigma,
        kz_mode=0,
        amplitude_m=1.0e-9,
    )

    initial_state = {
        "vx_0": local.vx.transpose(2, 1, 0).copy(),
        "vy_0": local.vy.transpose(2, 1, 0).copy(),
        "vz_0": local.vz.transpose(2, 1, 0).copy(),
        "sigmaxx_0": local.sxx.transpose(2, 1, 0).copy(),
        "sigmayy_0": local.syy.transpose(2, 1, 0).copy(),
        "sigmazz_0": local.szz.transpose(2, 1, 0).copy(),
        "sigmaxy_0": local.sxy.transpose(2, 1, 0).copy(),
        "sigmaxz_0": local.sxz.transpose(2, 1, 0).copy(),
        "sigmayz_0": local.syz.transpose(2, 1, 0).copy(),
    }
    initial_state = align_inrepo_staggered_state_to_deepwave(initial_state)

    solid_zyx = solid.transpose(2, 1, 0)
    material_lam = local.lam.transpose(2, 1, 0).copy()
    material_mu = local.mu.transpose(2, 1, 0).copy()
    material_buoyancy = np.zeros_like(material_lam)
    material_buoyancy[solid_zyx] = 1.0 / rho1
    material_lam[~solid_zyx] = 0.0
    material_mu[~solid_zyx] = 0.0

    tensor_state = {
        name: torch.as_tensor(value[None, :, :, :], dtype=torch.float32, device=device)
        for name, value in initial_state.items()
    }
    lamb_t = torch.as_tensor(material_lam, dtype=torch.float32, device=device)
    mu_t = torch.as_tensor(material_mu, dtype=torch.float32, device=device)
    buoyancy_t = torch.as_tensor(material_buoyancy, dtype=torch.float32, device=device)

    # In addition to the two propagation receivers, record the initial
    # velocity at several positions near the packet. Deepwave's first vx sample
    # is at t=-dt/2 and should read back the supplied vx_0 state exactly.
    readback_indices_x = [source_x, source_x + 4, source_x + 8]
    # A diagnostic anchor just outside the smaller "already PML-padded"
    # interpretation forces Deepwave to treat the supplied [nz,ny,nx]
    # fields as the unpadded model region. Without this, the shape is
    # ambiguous and Deepwave prefers the smaller padded interpretation.
    domain_extent_anchor_x = nx - 2
    combined_receiver_indices_x = (
        receiver_indices_x + readback_indices_x + [domain_extent_anchor_x]
    )
    receiver_zyx = [
        staggered_receiver_index_to_deepwave("P", (cz, cy, x))
        for x in combined_receiver_indices_x
    ]
    loc = torch.as_tensor(
        np.asarray(receiver_zyx, dtype=np.int64)[None, :, :],
        dtype=torch.long,
        device=device,
    )
    # Absorb outgoing scattered waves at all six outer faces in Deepwave.
    pml = pml_width
    with torch.no_grad():
        out = deepwave.elastic(
            lamb_t,
            mu_t,
            buoyancy_t,
            dx,
            dt,
            initial_state=tensor_state,
            nt=steps + 1,
            accuracy=accuracy,
            pml_width=pml,
            surface_method="ivm",
            courant_number=cfg.cfl_target,
            backend="auto",
            check_output_finite=True,
            receiver_locations_x=loc,
        )
    deepwave_all = out.receiver_amplitudes_x.detach().cpu().numpy()[0]
    deepwave_initial_readback = deepwave_all[:, 0]
    local_initial_readback = np.asarray([
        local.vx[x, cy, cz] for x in combined_receiver_indices_x
    ], dtype=float)
    readback_rows = [
        {
            "receiver_x_index": x,
            "local_initial_vx": float(local_initial_readback[i]),
            "deepwave_initial_receiver_vx": float(deepwave_initial_readback[i]),
            "absolute_error": float(abs(
                local_initial_readback[i] - deepwave_initial_readback[i]
            )),
        }
        for i, x in enumerate(combined_receiver_indices_x)
    ]
    initial_readback_relative_l2 = float(
        np.linalg.norm(local_initial_readback - deepwave_initial_readback)
        / (np.linalg.norm(local_initial_readback) + 1e-30)
    )
    deepwave_trace = deepwave_all[:len(receiver_indices_x), 1:steps + 1]

    # Advance the in-repository solver at Deepwave's actual internal time step.
    internal_dt = float(out.info.internal_dt)
    step_ratio = int(out.info.step_ratio)
    local.dt = internal_dt
    local.actual_cfl = local.max_cp * local.dt * np.sqrt(3.0) / local.dx
    local_trace = np.empty((len(receiver_indices_x), steps), dtype=float)
    local_energy = np.empty(steps, dtype=float)
    output_index = 0
    for n in range(steps * step_ratio):
        local.step()
        if (n + 1) % step_ratio == 0:
            local_trace[:, output_index] = [
                local.vx[x, cy, cz] for x in receiver_indices_x
            ]
            local_energy[output_index] = local.energy()
            output_index += 1
    if output_index != steps:
        raise RuntimeError("Local slot trace did not produce the expected samples")

    cp = cfg.cp_m_s
    result_rows = []
    half_window = int(round(1.25e-6 / dt))
    max_lag = min(200, max(1, steps // 2))
    max_accepted_lag_samples = 5
    for j, index in enumerate(receiver_indices_x):
        expected_arrival = abs(index - source_x) * dx / cp
        centre = int(round(expected_arrival / dt))
        lo = max(0, centre - half_window)
        hi = min(steps, centre + half_window)
        a = local_trace[j, lo:hi]
        b = deepwave_trace[j, lo:hi]
        raw_l2 = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-30))
        raw_corr = (
            float(np.corrcoef(a, b)[0, 1])
            if len(a) > 5 and np.std(a) > 0 and np.std(b) > 0 else 0.0
        )
        lag_values = np.arange(-max_lag, max_lag + 1)
        correlations = []
        for shift in lag_values:
            if shift < 0:
                aa, bb = a[-shift:], b[:len(b) + shift]
            elif shift > 0:
                aa, bb = a[:len(a) - shift], b[shift:]
            else:
                aa, bb = a, b
            correlations.append(
                float(np.corrcoef(aa, bb)[0, 1])
                if len(aa) > 5 and np.std(aa) > 0 and np.std(bb) > 0
                else np.nan
            )
        best = int(np.nanargmax(correlations))
        shift = int(lag_values[best])
        if shift < 0:
            best_a, best_b = a[-shift:], b[:len(b) + shift]
        elif shift > 0:
            best_a, best_b = a[:len(a) - shift], b[shift:]
        else:
            best_a, best_b = a, b
        best_l2 = float(
            np.linalg.norm(best_a - best_b) / (np.linalg.norm(best_a) + 1e-30)
        )
        best_corr = float(correlations[best])
        lag_at_search_boundary = bool(abs(shift) == max_lag)
        time_aligned = bool(abs(shift) <= max_accepted_lag_samples)
        # Separately score the primary P packet in a window tied to the
        # initial Gaussian spatial envelope: sigma_t = sigma_x / cp.
        # The 1.1 sigma_t half-width is fixed from the source definition,
        # not tuned from the observed receiver traces.
        primary_half_width_s = 1.1 * source_sigma / cp
        primary_half_width_samples = max(1, int(round(primary_half_width_s / dt)))
        primary_centre = centre
        primary_lo = max(0, primary_centre - primary_half_width_samples)
        primary_hi = min(
            steps, primary_centre + primary_half_width_samples + 1
        )
        primary_a = local_trace[j, primary_lo:primary_hi]
        primary_b = deepwave_trace[j, primary_lo:primary_hi]
        primary_raw_l2 = float(
            np.linalg.norm(primary_a - primary_b)
            / (np.linalg.norm(primary_a) + 1e-30)
        )
        primary_raw_corr = (
            float(np.corrcoef(primary_a, primary_b)[0, 1])
            if (len(primary_a) > 5 and np.std(primary_a) > 0
                and np.std(primary_b) > 0)
            else 0.0
        )
        primary_lags = np.arange(-max_accepted_lag_samples,
                                  max_accepted_lag_samples + 1)
        primary_correlations = []
        for primary_shift in primary_lags:
            if primary_shift < 0:
                pa, pb = primary_a[-primary_shift:], primary_b[:len(primary_b)+primary_shift]
            elif primary_shift > 0:
                pa, pb = primary_a[:len(primary_a)-primary_shift], primary_b[primary_shift:]
            else:
                pa, pb = primary_a, primary_b
            primary_correlations.append(
                float(np.corrcoef(pa, pb)[0, 1])
                if (len(pa) > 5 and np.std(pa) > 0 and np.std(pb) > 0)
                else np.nan
            )
        primary_best = int(np.nanargmax(primary_correlations))
        primary_shift = int(primary_lags[primary_best])
        if primary_shift < 0:
            primary_best_a = primary_a[-primary_shift:]
            primary_best_b = primary_b[:len(primary_b)+primary_shift]
        elif primary_shift > 0:
            primary_best_a = primary_a[:len(primary_a)-primary_shift]
            primary_best_b = primary_b[primary_shift:]
        else:
            primary_best_a, primary_best_b = primary_a, primary_b
        primary_best_l2 = float(
            np.linalg.norm(primary_best_a-primary_best_b)
            / (np.linalg.norm(primary_best_a)+1e-30)
        )
        primary_best_corr = float(primary_correlations[primary_best])
        primary_timing_pass = bool(abs(primary_shift) <= max_accepted_lag_samples)
        primary_status = (
            "agreement_on_primary_first_arrival"
            if (
                initial_readback_relative_l2 < 1e-5
                and primary_best_corr >= 0.90
                and primary_best_l2 <= 0.30
                and primary_timing_pass
            )
            else "NOT_VALIDATED: primary_first_arrival_mismatch"
        )
        result_rows.append({
            "receiver_x_index": index,
            "receiver_x_mm": index * dx_mm,
            "expected_direct_arrival_us": expected_arrival * 1e6,
            "window_start_us": lo * dt * 1e6,
            "window_end_us": hi * dt * 1e6,
            "relative_l2_error": raw_l2,
            "correlation": raw_corr,
            "best_integer_lag_samples": shift,
            "best_lag_time_ns": shift * dt * 1e9,
            "best_lag_at_search_boundary": lag_at_search_boundary,
            "within_accepted_timing_tolerance": time_aligned,
            "max_accepted_lag_samples": max_accepted_lag_samples,
            "relative_l2_error_best_lag": best_l2,
            "correlation_best_lag": best_corr,
            "full_window_match_status": (
                "good_trace_agreement"
                if (best_corr >= 0.90 and best_l2 <= 0.30
                    and time_aligned and not lag_at_search_boundary)
                else "NOT_VALIDATED: waveform_or_timing_mismatch"
            ),
            "primary_first_arrival_window_halfwidth_us": primary_half_width_s * 1e6,
            "primary_first_arrival_window_start_us": primary_lo * dt * 1e6,
            "primary_first_arrival_window_end_us": primary_hi * dt * 1e6,
            "primary_first_arrival_relative_l2_error": primary_raw_l2,
            "primary_first_arrival_correlation": primary_raw_corr,
            "primary_first_arrival_best_lag_samples": primary_shift,
            "primary_first_arrival_best_lag_time_ns": primary_shift * dt * 1e9,
            "primary_first_arrival_relative_l2_error_best_lag": primary_best_l2,
            "primary_first_arrival_correlation_best_lag": primary_best_corr,
            "primary_first_arrival_timing_pass": primary_timing_pass,
            "primary_first_arrival_status": primary_status,
        })

    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    trace_data = {"time_us": np.arange(steps) * dt * 1e6}
    for j, index in enumerate(receiver_indices_x):
        trace_data[f"in_repo_vx_x{index}"] = local_trace[j]
        trace_data[f"deepwave_vx_x{index}"] = deepwave_trace[j]
    pd.DataFrame(trace_data).to_csv(
        outdir / "deepwave_finite_slot_matched_receiver_traces.csv", index=False
    )
    energy_ratio = float(np.max(local_energy) / (local_energy[0] + 1e-30))
    report = {
        "evidence_type": "synthetic matched-initial-wavefield receiver comparison",
        "external_solver": "Deepwave elastic()",
        "external_solver_version": getattr(deepwave, "__version__", "unknown"),
        "grid_order_local": "[x,y,z]",
        "grid_order_deepwave": "[z,y,x]",
        "grid_shape_xyz": [nx, ny, nz],
        "grid_spacing_mm": dx_mm,
        "requested_output_dt_ns": dt_ns,
        "deepwave_internal_dt_ns": internal_dt * 1e9,
        "deepwave_step_ratio": step_ratio,
        "steps": steps,
        "accuracy": accuracy,
        "boundary_conditions_deepwave": "PML on all six outer faces",
        "pml_width_deepwave": pml,
        "deepwave_resolved_origin": list(out.info.origin),
        "deepwave_resolved_extent": list(out.info.extent),
        "deepwave_resolved_pml_width": list(out.info.pml_width),
        "domain_extent_anchor_x_index": domain_extent_anchor_x,
        "geometry": {
            "type": "finite three-dimensional rectangular voxel cavity",
            "slot_x_indices": [slot_x0, slot_x1],
            "slot_y_indices": [slot_y0, slot_y1],
            "slot_z_indices": [slot_z0, slot_z1],
            "length_mm": (slot_x1 - slot_x0) * dx_mm,
            "width_mm": (slot_y1 - slot_y0) * dx_mm,
            "height_mm": (slot_z1 - slot_z0) * dx_mm,
        },
        "source": {
            "mode": "P",
            "x_index": source_x,
            "y_index": cy,
            "z_index": cz,
            "frequency_hz": frequency,
            "initialisation": init,
        },
        "receiver_rows": result_rows,
        "initial_state_receiver_readback": readback_rows,
        "initial_state_receiver_readback_relative_l2_error": initial_readback_relative_l2,
        "initial_state_readback_pass": bool(initial_readback_relative_l2 < 1e-5),
        "local_energy_max_over_initial": energy_ratio,
        "local_energy_finite": bool(np.isfinite(local_energy).all()),
        "primary_first_arrival_match_status": (
            "agreement_on_primary_first_arrivals"
            if (
                all(
                    row["primary_first_arrival_status"]
                    == "agreement_on_primary_first_arrival"
                    for row in result_rows
                )
                and initial_readback_relative_l2 < 1e-5
                and list(out.info.extent) == [nz, ny, nx]
            )
            else "NOT_VALIDATED: one_or_more_primary_arrivals_disagree"
        ),
        "overall_waveform_match_status": (
            "agreement_on_full_receiver_time_series"
            if (
                all(
                    row["full_window_match_status"] == "good_trace_agreement"
                    for row in result_rows
                )
                and initial_readback_relative_l2 < 1e-5
                and list(out.info.extent) == [nz, ny, nx]
            )
            else "NOT_VALIDATED: full_receiver_time_series_disagrees_outside_primary_arrival_windows"
        ),
        "limitations": [
            "The primary P-arrival gate uses a predeclared half-width of 1.1 times source_sigma/cp; later scattered tails are evaluated separately in the full-window metrics.",
            "The cavity is a finite rectangular voxel void; it is not a measured or curved dental milling cavity.",
            "The local solver uses periodic outer boundaries while Deepwave uses PML on all six external faces; comparison windows are selected before expected local periodic-boundary returns reach the receivers.",
            "This is an identical initial-state numerical cross-check; it is not a physical experiment or crack-source validation.",
            "The local finite-difference scheme and Deepwave implementation are independent, so disagreement is a validation failure, not evidence to tune the data.",
            "No physical sensor, fixture, attenuation, grain anisotropy, or residual-stress model is included.",
        ],
    }
    (outdir / "deepwave_finite_slot_matched_comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    pd.DataFrame(result_rows).to_csv(
        outdir / "deepwave_finite_slot_matched_metrics.csv", index=False
    )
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
