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
    source_coords=np.asarray(
        [[source_z,y,x] for y in range(cy-7,cy+8)
         for x in range(cx-7,cx+8)],dtype=np.int64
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
    report={
        "evidence_type":"synthetic external full-3D staggered-grid elastic reference suite",
        "third_party_solver":"Deepwave",
        "version":interface["external_solver_version"],
        "normal_incidence_interface":interface,
        "traction_free_SH_surface":surface,
        "limitations":[
            "Independent external solver comparison is restricted to the specified planar two-layer and flat-surface cases.",
            "No external-model comparison for irregular dental milling geometry or crack-source fracture physics has yet been performed.",
            "The reference material is isotropic Y-TZP literature baseline, not a measured specimen.",
            "All outputs are synthetic numerical results, not physical validation.",
        ],
    }
    (outdir/"deepwave_reference_suite.json").write_text(
        json.dumps(report,indent=2),encoding="utf-8"
    )
    return report
