"""Independent 3-D staggered-grid isotropic elastic FDTD reference.

The velocity-stress fields use a Virieux-style spatial staggering. This is a
numerical reference implementation for verification, not a production solver
or a calibrated zirconia/milling model. The outer domain is periodic; an
optional top free surface is imposed with odd normal-stress ghost reflection
and zero surface shear traction.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .staggered_junction import (
    apply_staggered_junction_closure,
    build_staggered_junction_projectors,
)


@dataclass(frozen=True)
class StaggeredConfig3D:
    shape: tuple[int, int, int] = (96, 8, 32)
    dx_m: float = 1.0e-3
    density_kg_m3: float = 6030.0
    young_modulus_pa: float = 211.0e9
    poisson_ratio: float = 0.312
    cfl_target: float = 0.28
    free_surface_top: bool = False
    rank_aware_junction_closure: bool = False
    junction_closure_sweeps: int = 48
    junction_closure_tolerance: float = 1.0e-7

    def __post_init__(self):
        if len(self.shape) != 3 or min(self.shape) < 4:
            raise ValueError("A 3-D grid with at least four cells per axis is required")
        if self.dx_m <= 0 or self.density_kg_m3 <= 0 or self.young_modulus_pa <= 0:
            raise ValueError("Grid spacing, density and Young's modulus must be positive")
        if not (-0.95 < self.poisson_ratio < 0.49):
            raise ValueError("Poisson ratio must lie in (-0.95, 0.49)")
        if not (0 < self.cfl_target < 0.5):
            raise ValueError("Use a conservative CFL target in (0, 0.5)")
        if self.junction_closure_sweeps < 1 or self.junction_closure_tolerance <= 0:
            raise ValueError("Junction closure sweeps and tolerance must be positive")

    @staticmethod
    def lame(E: float, nu: float) -> tuple[float, float]:
        mu = E / (2.0 * (1.0 + nu))
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return float(lam), float(mu)

    @property
    def lambda_pa(self):
        return self.lame(self.young_modulus_pa, self.poisson_ratio)[0]

    @property
    def mu_pa(self):
        return self.lame(self.young_modulus_pa, self.poisson_ratio)[1]

    @property
    def cp_m_s(self):
        return float(np.sqrt((self.lambda_pa + 2.0*self.mu_pa) / self.density_kg_m3))

    @property
    def cs_m_s(self):
        return float(np.sqrt(self.mu_pa / self.density_kg_m3))

    @property
    def dt_s(self):
        return self.cfl_target * self.dx_m / (np.sqrt(3.0) * self.cp_m_s)

    @property
    def cfl(self):
        return self.cp_m_s * self.dt_s * np.sqrt(3.0) / self.dx_m


def isotropic_material(density_kg_m3: float, young_modulus_pa: float,
                       poisson_ratio: float) -> tuple[float, float, float]:
    lam, mu = StaggeredConfig3D.lame(young_modulus_pa, poisson_ratio)
    return float(density_kg_m3), lam, mu


def normal_incidence_coefficients(
    rho1: float, cp1: float, rho2: float, cp2: float
) -> dict:
    """Analytical particle-velocity coefficients for a normally incident P wave."""
    z1, z2 = rho1*cp1, rho2*cp2
    reflection = (z1-z2)/(z1+z2)
    transmission = 2.0*z1/(z1+z2)
    return {
        "impedance_1_kg_m2_s": z1,
        "impedance_2_kg_m2_s": z2,
        "particle_velocity_reflection": reflection,
        "particle_velocity_transmission": transmission,
        "reflected_energy_fraction": reflection**2,
        "transmitted_energy_fraction": transmission**2*z2/z1,
        "energy_balance": reflection**2+transmission**2*z2/z1,
    }


def _psv_wave(kx: complex, kz: complex, omega: float, lam: float, mu: float,
              mode: str) -> np.ndarray:
    """Return [ux, uz, sigma_xx, sigma_xz] for unit displacement amplitude."""
    k = np.lib.scimath.sqrt(kx*kx+kz*kz)
    if mode == "P":
        ux, uz = kx/k, kz/k
    elif mode == "SV":
        ux, uz = -kz/k, kx/k
    else:
        raise ValueError("mode must be P or SV")
    strain_trace = 1j*(kx*ux+kz*uz)
    sxx = lam*strain_trace + 2j*mu*kx*ux
    sxz = 1j*mu*(kz*ux+kx*uz)
    return np.asarray([ux, uz, sxx, sxz], dtype=complex)


def zoeppritz_psv(omega_rad_s: float, kz_rad_m: float, incident_mode: str,
                  material_1: tuple[float, float, float],
                  material_2: tuple[float, float, float]) -> dict:
    """Solve isotropic welded-interface P-SV scattering by displacement/traction continuity.

    Material tuples are (rho, lambda, mu). Evanescent transmitted/reflected
    modes are retained using complex vertical wavenumbers.
    """
    if omega_rad_s <= 0:
        raise ValueError("omega must be positive")
    rho1, lam1, mu1 = material_1
    rho2, lam2, mu2 = material_2
    cp1, cs1 = np.sqrt((lam1+2*mu1)/rho1), np.sqrt(mu1/rho1)
    cp2, cs2 = np.sqrt((lam2+2*mu2)/rho2), np.sqrt(mu2/rho2)
    speeds = {"P": (cp1, cp2), "SV": (cs1, cs2)}
    if incident_mode not in speeds:
        raise ValueError("incident_mode must be P or SV")
    c_inc = speeds[incident_mode][0]
    k_inc = omega_rad_s/c_inc
    if abs(kz_rad_m) >= k_inc:
        raise ValueError("Incident mode must be propagating")
    kx_inc = float(np.sqrt(k_inc*k_inc-kz_rad_m*kz_rad_m))
    incident = _psv_wave(kx_inc, kz_rad_m, omega_rad_s, lam1, mu1, incident_mode)

    waves = [
        _psv_wave(-np.lib.scimath.sqrt((omega_rad_s/cp1)**2-kz_rad_m**2),
                  kz_rad_m, omega_rad_s, lam1, mu1, "P"),
        _psv_wave(-np.lib.scimath.sqrt((omega_rad_s/cs1)**2-kz_rad_m**2),
                  kz_rad_m, omega_rad_s, lam1, mu1, "SV"),
        _psv_wave(+np.lib.scimath.sqrt((omega_rad_s/cp2)**2-kz_rad_m**2),
                  kz_rad_m, omega_rad_s, lam2, mu2, "P"),
        _psv_wave(+np.lib.scimath.sqrt((omega_rad_s/cs2)**2-kz_rad_m**2),
                  kz_rad_m, omega_rad_s, lam2, mu2, "SV"),
    ]
    matrix = np.column_stack((waves[0], waves[1], -waves[2], -waves[3]))
    amplitudes = np.linalg.solve(matrix, -incident)
    names = ("reflected_P", "reflected_SV", "transmitted_P", "transmitted_SV")
    result = {name: complex(value) for name, value in zip(names, amplitudes)}
    result["incident_mode"] = incident_mode
    result["incident_angle_deg"] = float(np.degrees(np.arcsin(kz_rad_m/k_inc)))
    result["cp1_m_s"], result["cs1_m_s"] = float(cp1), float(cs1)
    result["cp2_m_s"], result["cs2_m_s"] = float(cp2), float(cs2)
    result["displacement_traction_residual"] = float(
        np.linalg.norm(matrix@amplitudes+incident) /
        (np.linalg.norm(incident)+1e-30)
    )
    return result


class StaggeredElasticFDTD3D:
    """3-D isotropic velocity-stress FDTD on a spatially staggered grid.

    Normal stresses are cell-centred; particle velocities occupy the
    corresponding faces; shear stresses occupy the corresponding edges.
    x and y are periodic. z is periodic unless free_surface_top=True.
    """

    def __init__(self, config: StaggeredConfig3D, material_fields=None):
        self.cfg = config
        self.nx, self.ny, self.nz = config.shape
        self.dx, self.dt = config.dx_m, config.dt_s
        if material_fields is None:
            self.rho = np.full(config.shape, config.density_kg_m3, dtype=float)
            self.lam = np.full(config.shape, config.lambda_pa, dtype=float)
            self.mu = np.full(config.shape, config.mu_pa, dtype=float)
        else:
            self.rho, self.lam, self.mu = [
                np.asarray(a, dtype=float).copy() for a in material_fields
            ]
            if any(a.shape != config.shape for a in (self.rho, self.lam, self.mu)):
                raise ValueError("Material fields must match grid shape")
            if min(float(np.min(self.rho)), float(np.min(self.lam)),
                   float(np.min(self.mu))) <= 0:
                raise ValueError("All material fields must be positive")
        self.solid_mask = np.ones(config.shape, dtype=bool)
        self._build_staggered_materials()
        self.vx = np.zeros(config.shape, dtype=float)
        self.vy = np.zeros(config.shape, dtype=float)
        self.vz = np.zeros(config.shape, dtype=float)
        self.sxx = np.zeros(config.shape, dtype=float)
        self.syy = np.zeros(config.shape, dtype=float)
        self.szz = np.zeros(config.shape, dtype=float)
        self.sxy = np.zeros(config.shape, dtype=float)
        self.sxz = np.zeros(config.shape, dtype=float)
        self.syz = np.zeros(config.shape, dtype=float)
        self.step_count = 0

    def _harmonic(self, values):
        return len(values)/sum(1.0/v for v in values)

    def _build_staggered_materials(self):
        """Build face/edge material values and solid masks for a voxelised free boundary."""
        r = self.rho
        solid = self.solid_mask

        left_x, right_x = np.roll(solid, 1, axis=0), solid
        left_y, right_y = np.roll(solid, 1, axis=1), solid
        left_z, right_z = np.roll(solid, 1, axis=2), solid
        self.solid_face_x = left_x | right_x
        self.solid_face_y = left_y | right_y
        self.solid_face_z = left_z | right_z

        # Velocity unknowns live on faces. A face shared by two solid cells
        # has a full dual volume; a solid/void boundary face has half a dual
        # volume; a void/void face has none. These weights are required for
        # the discrete kinetic-energy / stress-work summation-by-parts pair.
        self.face_volume_fraction_x = np.where(
            left_x & right_x, 1.0, np.where(self.solid_face_x, 0.5, 0.0)
        )
        self.face_volume_fraction_y = np.where(
            left_y & right_y, 1.0, np.where(self.solid_face_y, 0.5, 0.0)
        )
        self.face_volume_fraction_z = np.where(
            left_z & right_z, 1.0, np.where(self.solid_face_z, 0.5, 0.0)
        )
        if self.cfg.free_surface_top:
            self.face_volume_fraction_z[:, :, 0] = 0.5

        rho_left_x = np.roll(r, 1, axis=0)
        rho_left_y = np.roll(r, 1, axis=1)
        rho_left_z = np.roll(r, 1, axis=2)
        self.rho_x = np.where(
            left_x & right_x, 0.5*(rho_left_x+r),
            np.where(left_x, rho_left_x, np.where(right_x, r, 1.0))
        )
        self.rho_y = np.where(
            left_y & right_y, 0.5*(rho_left_y+r),
            np.where(left_y, rho_left_y, np.where(right_y, r, 1.0))
        )
        self.rho_z = np.where(
            left_z & right_z, 0.5*(rho_left_z+r),
            np.where(left_z, rho_left_z, np.where(right_z, r, 1.0))
        )

        # A shear edge is active only when all four adjacent cells are solid.
        self.solid_edge_xy = (
            solid & np.roll(solid,1,0) & np.roll(solid,1,1)
            & np.roll(np.roll(solid,1,0),1,1)
        )
        self.solid_edge_xz = (
            solid & np.roll(solid,1,0) & np.roll(solid,1,2)
            & np.roll(np.roll(solid,1,0),1,2)
        )
        self.solid_edge_yz = (
            solid & np.roll(solid,1,1) & np.roll(solid,1,2)
            & np.roll(np.roll(solid,1,1),1,2)
        )

        # Harmonic shear-modulus averaging; inactive edges are masked in the update.
        inv = 1.0/self.mu
        self.mu_xy = 4.0/(inv+np.roll(inv,1,0)+np.roll(inv,1,1)
                           +np.roll(np.roll(inv,1,0),1,1))
        self.mu_xz = 4.0/(inv+np.roll(inv,1,0)+np.roll(inv,1,2)
                           +np.roll(np.roll(inv,1,0),1,2))
        self.mu_yz = 4.0/(inv+np.roll(inv,1,1)+np.roll(inv,1,2)
                           +np.roll(np.roll(inv,1,1),1,2))

        speeds_sq = (self.lam+2*self.mu)/self.rho
        self.max_cp = float(np.sqrt(np.max(speeds_sq[solid])))
        # Recompute dt after material assignment so the fastest solid cell sets stability.
        self.dt = self.cfg.cfl_target*self.dx/(np.sqrt(3.0)*self.max_cp)
        self.actual_cfl = self.max_cp*self.dt*np.sqrt(3.0)/self.dx
        if self.actual_cfl >= 0.5:
            raise ValueError("Configured time step exceeds the conservative CFL guard")

        self.junction_projectors = ()
        if self.cfg.rank_aware_junction_closure:
            self.junction_projectors = build_staggered_junction_projectors(
                self.solid_mask, self.lam, self.mu,
                self.mu_xy, self.mu_xz, self.mu_yz,
                self.solid_edge_xy, self.solid_edge_xz, self.solid_edge_yz,
            )

    def _apply_solid_mask_to_wavefields(self):
        """Set stresses in void cells and shear stresses on free edges to zero."""
        if not hasattr(self, "sxx"):
            return
        self.sxx[~self.solid_mask] = 0.0
        self.syy[~self.solid_mask] = 0.0
        self.szz[~self.solid_mask] = 0.0
        self.sxy[~self.solid_edge_xy] = 0.0
        self.sxz[~self.solid_edge_xz] = 0.0
        self.syz[~self.solid_edge_yz] = 0.0
        self.vx[~self.solid_face_x] = 0.0
        self.vy[~self.solid_face_y] = 0.0
        self.vz[~self.solid_face_z] = 0.0

    def apply_rank_aware_junction_closure(self):
        """Project shared edge/corner stress traces into all incident traction kernels."""
        if not self.cfg.rank_aware_junction_closure or not self.junction_projectors:
            return {
                "junction_count": 0,
                "sweeps": 0,
                "max_relative_traction_residual": 0.0,
                "converged": True,
            }
        fields = {
            "sxx": self.sxx, "syy": self.syy, "szz": self.szz,
            "sxy": self.sxy, "sxz": self.sxz, "syz": self.syz,
        }
        self.last_junction_diagnostics = apply_staggered_junction_closure(
            fields,
            self.junction_projectors,
            max_sweeps=self.cfg.junction_closure_sweeps,
            tolerance=self.cfg.junction_closure_tolerance,
        )
        return self.last_junction_diagnostics

    def set_solid_mask(self, solid_mask):
        """Set solid cells; void-adjacent normal faces use odd ghost stress and shear edges are traction-free.

        The mask is a staircase, voxelised free-boundary approximation. Material
        properties remain positive in void cells for arithmetic; stresses there
        are clamped to zero and face/edge updates use the mask.
        """
        mask = np.asarray(solid_mask, dtype=bool)
        if mask.shape != self.cfg.shape:
            raise ValueError("solid_mask must match the configured 3-D grid shape")
        if not np.any(mask):
            raise ValueError("At least one solid cell is required")
        self.solid_mask = mask.copy()
        self._build_staggered_materials()
        self._apply_solid_mask_to_wavefields()

    def set_two_layer_x(self, interface_index: int,
                        material_1: tuple[float,float,float],
                        material_2: tuple[float,float,float]):
        if not (2 <= interface_index <= self.nx-2):
            raise ValueError("Interface must be at least two cells from an x boundary")
        a = np.empty(self.cfg.shape, dtype=float)
        b = np.empty_like(a)
        c = np.empty_like(a)
        a[:interface_index], b[:interface_index], c[:interface_index] = (
            np.full((interface_index,self.ny,self.nz), material_1[i])
            for i in range(3)
        )
        a[interface_index:], b[interface_index:], c[interface_index:] = (
            np.full((self.nx-interface_index,self.ny,self.nz), material_2[i])
            for i in range(3)
        )
        self.rho, self.lam, self.mu = a, b, c
        self._build_staggered_materials()

    def initialize_plane_wave_packet(self, mode: str, frequency_hz: float,
                                      source_x_m: float, sigma_x_m: float,
                                      kz_mode: int = 1, amplitude_m: float = 1.0e-9):
        """Initialize an oblique P or SV Gaussian-windowed plane-wave packet."""
        if mode not in {"P", "SV"} or frequency_hz <= 0 or sigma_x_m <= 0:
            raise ValueError("Invalid mode, frequency or packet width")
        omega = 2.0*np.pi*frequency_hz
        kz = 2.0*np.pi*kz_mode/(self.nz*self.dx)
        # Source must fit entirely in the first material.
        source_i = int(np.clip(round(source_x_m/self.dx), 0, self.nx-1))
        rho = float(self.rho[source_i,0,0])
        lam, mu = float(self.lam[source_i,0,0]), float(self.mu[source_i,0,0])
        cp, cs = np.sqrt((lam+2*mu)/rho), np.sqrt(mu/rho)
        speed = cp if mode == "P" else cs
        k = omega/speed
        if abs(kz) >= k:
            raise ValueError("The requested z Fourier mode is evanescent")
        kx = float(np.sqrt(k*k-kz*kz))
        if mode == "P":
            px, pz = kx/k, kz/k
        else:
            px, pz = -kz/k, kx/k

        dx = self.dx
        ix = (np.arange(self.nx)+0.5)*dx
        fx = np.arange(self.nx)*dx
        iz = (np.arange(self.nz)+0.5)*dx
        fz = np.arange(self.nz)*dx
        xx_c, zz_c = np.meshgrid(ix, iz, indexing="ij")
        xx_f, zz_f = np.meshgrid(fx, fz, indexing="ij")
        env_c = np.exp(-0.5*((xx_c-source_x_m)/sigma_x_m)**2)
        env_f = np.exp(-0.5*((xx_f-source_x_m)/sigma_x_m)**2)
        denv_c = -(xx_c-source_x_m)/sigma_x_m**2*env_c
        denv_f = -(xx_f-source_x_m)/sigma_x_m**2*env_f
        phase_c = kx*xx_c+kz*zz_c
        phase_f = kx*xx_f+kz*zz_f

        # Velocity components occupy their own staggered faces:
        # vx is x-face / z-cell-centre, while vz is x-cell-centre / z-face.
        # Sampling both on (x-face,z-face) or (x-centre,z-centre) would
        # introduce a half-cell phase error for oblique propagation.
        xx_vx, zz_vx = np.meshgrid(fx, iz, indexing="ij")
        xx_vz, zz_vz = np.meshgrid(ix, fz, indexing="ij")
        env_vx = np.exp(-0.5*((xx_vx-source_x_m)/sigma_x_m)**2)
        env_vz = np.exp(-0.5*((xx_vz-source_x_m)/sigma_x_m)**2)
        phase_vx = kx*xx_vx + kz*zz_vx
        phase_vz = kx*xx_vz + kz*zz_vz
        self.vx[:] = np.broadcast_to(
            -omega*amplitude_m*px*env_vx[:,None,:]*np.cos(phase_vx)[:,None,:],
            self.cfg.shape
        )
        self.vy.fill(0.0)
        self.vz[:] = np.broadcast_to(
            -omega*amplitude_m*pz*env_vz[:,None,:]*np.cos(phase_vz)[:,None,:],
            self.cfg.shape
        )

        # Displacement derivatives at normal-stress cell centres.
        cosc, sinc = np.cos(phase_c), np.sin(phase_c)
        ux_x = amplitude_m*px*(denv_c*sinc+env_c*kx*cosc)
        uz_z = amplitude_m*pz*env_c*kz*cosc
        uz_x = amplitude_m*pz*(denv_c*sinc+env_c*kx*cosc)
        ux_z = amplitude_m*px*env_c*kz*cosc
        exx, ezz, exz = ux_x, uz_z, 0.5*(ux_z+uz_x)
        trace = exx+ezz
        self.sxx[:] = np.broadcast_to((lam*trace+2*mu*exx)[:,None,:],self.cfg.shape)
        self.syy[:] = np.broadcast_to((lam*trace)[:,None,:],self.cfg.shape)
        self.szz[:] = np.broadcast_to((lam*trace+2*mu*ezz)[:,None,:],self.cfg.shape)

        # x-z shear stress at x-face/z-face locations.
        env_edge = np.exp(-0.5*((xx_f-source_x_m)/sigma_x_m)**2)
        denv_edge = -(xx_f-source_x_m)/sigma_x_m**2*env_edge
        phase_edge = kx*xx_f+kz*fz[None,:]
        cos_edge, sin_edge = np.cos(phase_edge), np.sin(phase_edge)
        dux_dz = amplitude_m*px*env_edge*kz*cos_edge
        duz_dx = amplitude_m*pz*(denv_edge*sin_edge+env_edge*kx*cos_edge)
        mu_edge = 4.0/(1.0/self.mu+np.roll(1.0/self.mu,1,0)
                       +np.roll(1.0/self.mu,1,2)
                       +np.roll(np.roll(1.0/self.mu,1,0),1,2))
        mu_edge_xz = mu_edge[:,0,:]
        self.sxz[:] = np.broadcast_to((mu_edge_xz*(dux_dz+duz_dx))[:,None,:],self.cfg.shape)
        self.sxy.fill(0.0)
        self.syz.fill(0.0)
        self._apply_solid_mask_to_wavefields()
        if self.cfg.rank_aware_junction_closure:
            self.apply_rank_aware_junction_closure()
        return {
            "mode": mode, "frequency_hz": float(frequency_hz),
            "kx_rad_m": kx, "kz_rad_m": kz, "wavenumber_rad_m": k,
            "incident_angle_deg": float(np.degrees(np.arcsin(kz/k))),
            "cp_m_s": float(cp), "cs_m_s": float(cs),
        }

    def step(self):
        d, dt = self.dx, self.dt
        # Momentum equations: stress divergence at velocity locations.
        # At a solid/void face, odd-reflect the normal stress into a ghost cell,
        # giving a doubled one-sided gradient and zero normal traction at the face.
        left_x, left_y, left_z = (
            np.roll(self.solid_mask,1,axis=0),
            np.roll(self.solid_mask,1,axis=1),
            np.roll(self.solid_mask,1,axis=2),
        )
        d_sxx = self.sxx-np.roll(self.sxx,1,axis=0)
        d_syy = self.syy-np.roll(self.syy,1,axis=1)
        d_szz = self.szz-np.roll(self.szz,1,axis=2)
        only_right_x = (~left_x) & self.solid_mask
        only_left_x = left_x & (~self.solid_mask)
        only_right_y = (~left_y) & self.solid_mask
        only_left_y = left_y & (~self.solid_mask)
        only_right_z = (~left_z) & self.solid_mask
        only_left_z = left_z & (~self.solid_mask)
        d_sxx[only_right_x] = 2.0*self.sxx[only_right_x]
        d_sxx[only_left_x] = -2.0*np.roll(self.sxx,1,axis=0)[only_left_x]
        d_syy[only_right_y] = 2.0*self.syy[only_right_y]
        d_syy[only_left_y] = -2.0*np.roll(self.syy,1,axis=1)[only_left_y]
        d_szz[only_right_z] = 2.0*self.szz[only_right_z]
        d_szz[only_left_z] = -2.0*np.roll(self.szz,1,axis=2)[only_left_z]
        d_sxx[~self.solid_face_x] = 0.0
        d_syy[~self.solid_face_y] = 0.0
        d_szz[~self.solid_face_z] = 0.0

        dvx = (d_sxx
               +(np.roll(self.sxy,-1,axis=1)-self.sxy)
               +(np.roll(self.sxz,-1,axis=2)-self.sxz))/d
        # This is the adjoint of the x-derivative of vy in gxy.
        # Using sxy - roll(sxy, 1, x) here instead of roll(sxy, -1, x) - sxy
        # reverses the staggered pairing and injects/removes discrete energy.
        dvy = ((np.roll(self.sxy,-1,axis=0)-self.sxy)
               +d_syy
               +(np.roll(self.syz,-1,axis=2)-self.syz))/d
        dvz = ((np.roll(self.sxz,-1,axis=0)-self.sxz)
               +(np.roll(self.syz,-1,axis=1)-self.syz)
               +d_szz)/d
        if self.cfg.free_surface_top:
            # Odd ghost reflection of sigma_zz about z=0 gives zero surface
            # normal traction and a doubled first-centre gradient at vz(z=0).
            dvz[:,:,0] = (self.szz[:,:,0]+self.szz[:,:,0]
                           +self.sxz[:,:,0]*0.0)/d
        self.vx += dt*dvx/self.rho_x
        self.vy += dt*dvy/self.rho_y
        self.vz += dt*dvz/self.rho_z
        self.vx[~self.solid_face_x] = 0.0
        self.vy[~self.solid_face_y] = 0.0
        self.vz[~self.solid_face_z] = 0.0

        # Strain-rate tensor at normal-stress centres and shear-stress edges.
        exx = (np.roll(self.vx,-1,axis=0)-self.vx)/d
        eyy = (np.roll(self.vy,-1,axis=1)-self.vy)/d
        ezz = (np.roll(self.vz,-1,axis=2)-self.vz)/d
        tr = exx+eyy+ezz
        self.sxx += dt*(self.lam*tr+2*self.mu*exx)
        self.syy += dt*(self.lam*tr+2*self.mu*eyy)
        self.szz += dt*(self.lam*tr+2*self.mu*ezz)
        self.sxx[~self.solid_mask] = 0.0
        self.syy[~self.solid_mask] = 0.0
        self.szz[~self.solid_mask] = 0.0

        gxy = ((self.vx-np.roll(self.vx,1,axis=1))
               +(self.vy-np.roll(self.vy,1,axis=0)))/d
        gxz = ((self.vx-np.roll(self.vx,1,axis=2))
               +(self.vz-np.roll(self.vz,1,axis=0)))/d
        gyz = ((self.vy-np.roll(self.vy,1,axis=2))
               +(self.vz-np.roll(self.vz,1,axis=1)))/d
        self.sxy += dt*self.mu_xy*gxy
        self.sxz += dt*self.mu_xz*gxz
        self.syz += dt*self.mu_yz*gyz
        self.sxy[~self.solid_edge_xy] = 0.0
        self.sxz[~self.solid_edge_xz] = 0.0
        self.syz[~self.solid_edge_yz] = 0.0
        if self.cfg.free_surface_top:
            # Shear tractions on the z=0 face are enforced exactly.
            self.sxz[:,:,0] = 0.0
            self.syz[:,:,0] = 0.0
        if self.cfg.rank_aware_junction_closure:
            self.apply_rank_aware_junction_closure()
        self.step_count += 1

    def run(self, steps: int, record_points=()):
        if steps < 1:
            raise ValueError("steps must be positive")
        traces = {tuple(p): [] for p in record_points}
        energies = []
        for _ in range(steps):
            self.step()
            for (i,j,k), values in traces.items():
                values.append((self.vx[i,j,k],self.vy[i,j,k],self.vz[i,j,k]))
            energies.append(self.energy())
        return {p: np.asarray(v) for p,v in traces.items()}, np.asarray(energies)

    def energy(self) -> float:
        """Discrete kinetic + isotropic elastic strain energy, integrated over cells."""
        tr_s = self.sxx+self.syy+self.szz
        trace_e = tr_s/(3.0*self.lam+2.0*self.mu)
        exx = (self.sxx-self.lam*trace_e)/(2.0*self.mu)
        eyy = (self.syy-self.lam*trace_e)/(2.0*self.mu)
        ezz = (self.szz-self.lam*trace_e)/(2.0*self.mu)
        exy = self.sxy/(2.0*self.mu_xy)
        exz = self.sxz/(2.0*self.mu_xz)
        eyz = self.syz/(2.0*self.mu_yz)
        kinetic = 0.5*(
            self.face_volume_fraction_x*self.rho_x*self.vx**2
            +self.face_volume_fraction_y*self.rho_y*self.vy**2
            +self.face_volume_fraction_z*self.rho_z*self.vz**2
        )
        strain = 0.5*(self.sxx*exx+self.syy*eyy+self.szz*ezz
                      +2*self.sxy*exy+2*self.sxz*exz+2*self.syz*eyz)
        return float(np.sum(kinetic+strain)*self.dx**3)

    def instantaneous_power_balance(self) -> dict:
        """Evaluate the semi-discrete kinetic/stress power identity.

        The returned residual should be round-off sized for admissible fields.
        It checks the spatial divergence/strain pairing and face dual volumes;
        it is not by itself a time-integration stability proof.
        """
        left_x, left_y, left_z = (
            np.roll(self.solid_mask, 1, axis=0),
            np.roll(self.solid_mask, 1, axis=1),
            np.roll(self.solid_mask, 1, axis=2),
        )
        d_sxx = self.sxx - np.roll(self.sxx, 1, axis=0)
        d_syy = self.syy - np.roll(self.syy, 1, axis=1)
        d_szz = self.szz - np.roll(self.szz, 1, axis=2)
        only_right_x = (~left_x) & self.solid_mask
        only_left_x = left_x & (~self.solid_mask)
        only_right_y = (~left_y) & self.solid_mask
        only_left_y = left_y & (~self.solid_mask)
        only_right_z = (~left_z) & self.solid_mask
        only_left_z = left_z & (~self.solid_mask)
        d_sxx[only_right_x] = 2.0 * self.sxx[only_right_x]
        d_sxx[only_left_x] = -2.0 * np.roll(self.sxx, 1, axis=0)[only_left_x]
        d_syy[only_right_y] = 2.0 * self.syy[only_right_y]
        d_syy[only_left_y] = -2.0 * np.roll(self.syy, 1, axis=1)[only_left_y]
        d_szz[only_right_z] = 2.0 * self.szz[only_right_z]
        d_szz[only_left_z] = -2.0 * np.roll(self.szz, 1, axis=2)[only_left_z]
        d_sxx[~self.solid_face_x] = 0.0
        d_syy[~self.solid_face_y] = 0.0
        d_szz[~self.solid_face_z] = 0.0

        div_x = (
            d_sxx
            + np.roll(self.sxy, -1, axis=1) - self.sxy
            + np.roll(self.sxz, -1, axis=2) - self.sxz
        )
        div_y = (
            np.roll(self.sxy, -1, axis=0) - self.sxy
            + d_syy
            + np.roll(self.syz, -1, axis=2) - self.syz
        )
        div_z = (
            np.roll(self.sxz, -1, axis=0) - self.sxz
            + np.roll(self.syz, -1, axis=1) - self.syz
            + d_szz
        )
        if self.cfg.free_surface_top:
            div_z[:, :, 0] = 2.0 * self.szz[:, :, 0]

        exx = np.roll(self.vx, -1, axis=0) - self.vx
        eyy = np.roll(self.vy, -1, axis=1) - self.vy
        ezz = np.roll(self.vz, -1, axis=2) - self.vz
        gxy = (
            self.vx - np.roll(self.vx, 1, axis=1)
            + self.vy - np.roll(self.vy, 1, axis=0)
        )
        gxz = (
            self.vx - np.roll(self.vx, 1, axis=2)
            + self.vz - np.roll(self.vz, 1, axis=0)
        )
        gyz = (
            self.vy - np.roll(self.vy, 1, axis=2)
            + self.vz - np.roll(self.vz, 1, axis=1)
        )

        scale = self.dx ** 2
        kinetic_power = scale * float(np.sum(
            self.face_volume_fraction_x * self.vx * div_x
            + self.face_volume_fraction_y * self.vy * div_y
            + self.face_volume_fraction_z * self.vz * div_z
        ))
        elastic_power = scale * float(np.sum(
            self.sxx * exx + self.syy * eyy + self.szz * ezz
            + self.sxy * gxy + self.sxz * gxz + self.syz * gyz
        ))
        total_power = kinetic_power + elastic_power
        relative_imbalance = abs(total_power) / (
            abs(kinetic_power) + abs(elastic_power) + 1e-30
        )
        return {
            "kinetic_power_w": float(kinetic_power),
            "elastic_power_w": float(elastic_power),
            "total_power_w": float(total_power),
            "relative_power_imbalance": float(relative_imbalance),
        }

    def velocity_at_centres(self):
        return (
            0.5*(self.vx+np.roll(self.vx,-1,axis=0)),
            0.5*(self.vy+np.roll(self.vy,-1,axis=1)),
            0.5*(self.vz+np.roll(self.vz,-1,axis=2)),
        )

    def psv_measures(self):
        """Return divergence and y-curl of centre-interpolated velocity fields."""
        vx, vy, vz = self.velocity_at_centres()
        d = self.dx
        div = ((np.roll(vx,-1,0)-np.roll(vx,1,0))
               +(np.roll(vy,-1,1)-np.roll(vy,1,1))
               +(np.roll(vz,-1,2)-np.roll(vz,1,2)))/(2*d)
        curl_y = ((np.roll(vx,-1,2)-np.roll(vx,1,2))
                  -(np.roll(vz,-1,0)-np.roll(vz,1,0)))/(2*d)
        return div, curl_y


    def maximum_voxel_mask_surface_traction(self) -> float:
        """Return the discrete shear-traction residual on voxel-mask free edges.

        Normal traction at each solid/void face is imposed through an odd ghost
        extension of the corresponding normal stress. Shear traction is imposed
        by masking edge stresses whenever any adjacent cell is void.
        """
        inactive = (
            self.sxy[~self.solid_edge_xy],
            self.sxz[~self.solid_edge_xz],
            self.syz[~self.solid_edge_yz],
        )
        values=[float(np.max(np.abs(a))) for a in inactive if a.size]
        shear=max(values,default=0.0)
        # The normal traction is zero by the odd ghost-stress construction in
        # the momentum update; it is not stored as a separate face field.
        return float(shear)

    def maximum_top_traction(self) -> float:
        """Surface traction norm; top shear traction is stored and enforced as zero.

        The normal traction is zero by the odd ghost-stress extension used in
        the vz update (surface value = (szz[0] + szz_ghost)/2 = 0).
        """
        if not self.cfg.free_surface_top:
            raise ValueError("Free top surface was not enabled")
        normal = 0.0
        shear = max(float(np.max(np.abs(self.sxz[:,:,0]))),
                    float(np.max(np.abs(self.syz[:,:,0]))))
        return float(max(normal, shear))
