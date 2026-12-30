"""3-D isotropic vector-elastodynamic FDTD research surrogate.

This is a coarse collocated-grid prototype, not a validated elastic FEM solver.
Material constants are configurable literature baselines; source, fixture,
sensor and removed-stock response are not calibrated to a physical milling rig.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .config import CLASS_TO_ID, EVENT_CLASSES
from .geometry import RemainingStock


@dataclass(frozen=True)
class ElasticConfig:
    length_mm: float = 40.0
    width_mm: float = 30.0
    height_mm: float = 10.0
    grid_spacing_mm: float = 3.0
    padding_mm: float = 6.0
    sample_rate_hz: float = 2.0e6
    n_samples: int = 96
    source_frequency_hz: float = 100.0e3
    # NIST Y-TZP reference at room temperature: rho=6.03 g/cm3, E=211 GPa,
    # nu=0.312. P/S speeds below are derived assuming isotropic elasticity.
    zirconia_density_kg_m3: float = 6030.0
    zirconia_young_modulus_pa: float = 211.0e9
    zirconia_poisson_ratio: float = 0.312
    heterogeneity_std: float = 0.015
    density_heterogeneity_fraction: float = 0.20
    fixture_density_kg_m3: float = 1200.0
    fixture_young_modulus_pa: float = 3.0e9
    fixture_poisson_ratio: float = 0.35
    # Removed stock is a damped low-impedance SOLID proxy, not air/free surface.
    void_proxy_density_kg_m3: float = 1200.0
    void_proxy_young_modulus_pa: float = 1.0e9
    void_proxy_poisson_ratio: float = 0.30
    material_damping_per_s: float = 1.5e4
    fixture_damping_per_s: float = 3.0e4
    void_damping_per_s: float = 2.0e6
    sponge_strength_per_s: float = 1.5e6
    cfl_target: float = 0.32
    noise_std: float = 0.008
    seed: int = 31415
    sensor_positions_mm: tuple | None = None

    def __post_init__(self):
        if min(self.length_mm, self.width_mm, self.height_mm, self.grid_spacing_mm) <= 0:
            raise ValueError("Geometry dimensions and grid spacing must be positive")
        if self.sample_rate_hz <= 0 or self.n_samples < 8 or self.source_frequency_hz <= 0:
            raise ValueError("Sampling inputs must be positive")
        if self.zirconia_density_kg_m3 <= 0 or self.zirconia_young_modulus_pa <= 0:
            raise ValueError("Zirconia density and modulus must be positive")
        if not (-0.95 < self.zirconia_poisson_ratio < 0.49):
            raise ValueError("Poisson ratio must lie in (-0.95, 0.49)")
        if not (0 < self.cfl_target < 0.5):
            raise ValueError("CFL target must lie in (0, 0.5)")
        if self.heterogeneity_std < 0 or self.noise_std < 0:
            raise ValueError("Noise and heterogeneity cannot be negative")

    @staticmethod
    def lame(E, nu):
        mu = E / (2 * (1 + nu))
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        return float(lam), float(mu)

    @property
    def lame_lambda_pa(self):
        return self.lame(self.zirconia_young_modulus_pa, self.zirconia_poisson_ratio)[0]

    @property
    def shear_modulus_pa(self):
        return self.lame(self.zirconia_young_modulus_pa, self.zirconia_poisson_ratio)[1]

    @property
    def p_wave_speed_m_s(self):
        return float(np.sqrt((self.lame_lambda_pa + 2 * self.shear_modulus_pa) /
                             self.zirconia_density_kg_m3))

    @property
    def s_wave_speed_m_s(self):
        return float(np.sqrt(self.shear_modulus_pa / self.zirconia_density_kg_m3))

    @property
    def sensors_mm(self):
        if self.sensor_positions_mm is not None:
            return self.sensor_positions_mm
        return ((-2.5, self.width_mm/2, self.height_mm/2),
                (self.length_mm+2.5, self.width_mm/2, self.height_mm/2),
                (self.length_mm/2, -2.5, self.height_mm/2),
                (self.length_mm/2, self.width_mm+2.5, self.height_mm/2),
                (self.length_mm/2, self.width_mm/2, self.height_mm+2.5))

    @property
    def dx_m(self):
        return self.grid_spacing_mm * 1e-3

    @property
    def max_wave_speed_m_s(self):
        lam_f, mu_f = self.lame(self.fixture_young_modulus_pa, self.fixture_poisson_ratio)
        cp_f = np.sqrt((lam_f + 2*mu_f) / self.fixture_density_kg_m3)
        # Conservative bound for the smooth stiffness/density perturbation.
        return float(max(self.p_wave_speed_m_s * (1 + 2*self.heterogeneity_std), cp_f))

    @property
    def dt_substeps(self):
        dt_max = self.cfl_target * self.dx_m / (np.sqrt(3) * self.max_wave_speed_m_s)
        return max(1, int(np.ceil((1/self.sample_rate_hz) / dt_max)))

    @property
    def dt_s(self):
        return 1 / (self.sample_rate_hz * self.dt_substeps)

    @property
    def cfl(self):
        return self.max_wave_speed_m_s * self.dt_s * np.sqrt(3) / self.dx_m


class ElasticWaveFDTD:
    """Three-component displacement solver for the isotropic Navier-Cauchy equation."""

    def __init__(self, stock: RemainingStock, config: ElasticConfig, rng=None):
        self.stock, self.cfg = stock, config
        self.rng = rng if rng is not None else np.random.default_rng(config.seed)
        p, d = config.padding_mm, config.grid_spacing_mm
        self.axes = tuple(np.arange(-p, L+p+0.25*d, d)
                          for L in (config.length_mm, config.width_mm, config.height_mm))
        self.shape = tuple(len(a) for a in self.axes)
        if min(self.shape) < 4 or config.cfl >= 0.5:
            raise ValueError("Grid too small or explicit elastic time step unstable")
        self.rho, self.lam, self.mu, self.damp, self.solid = self._materials()
        self.sensors = tuple(self._nearest(s) for s in config.sensors_mm)
        if len(set(self.sensors)) != len(self.sensors):
            raise ValueError("Sensor positions must map to distinct grid nodes")

    def _nearest(self, point):
        return tuple(int(np.argmin(np.abs(a-v))) for a, v in zip(self.axes, point))

    def _materials(self):
        c = self.cfg
        xx, yy, zz = np.meshgrid(*self.axes, indexing="ij")
        inside = ((xx >= 0) & (xx <= c.length_mm) & (yy >= 0) &
                  (yy <= c.width_mm) & (zz >= 0) & (zz <= c.height_mm))
        ids = [np.clip(np.rint(a/L*(n-1)).astype(int), 0, n-1)
               for a, L, n in zip((xx, yy, zz),
                                  (c.length_mm, c.width_mm, c.height_mm),
                                  (self.stock.nx, self.stock.ny, self.stock.nz))]
        solid = inside & self.stock.occupancy[ids[0], ids[1], ids[2]].astype(bool)
        void, fixture = inside & ~solid, ~inside
        rand = gaussian_filter(self.rng.normal(size=self.shape), 0.9)
        rand /= np.std(rand) + 1e-12
        E = c.zirconia_young_modulus_pa * np.maximum(0.2, 1+c.heterogeneity_std*rand)
        rho = c.zirconia_density_kg_m3 * (
            1+c.density_heterogeneity_fraction*c.heterogeneity_std*rand)
        lam0, mu0 = c.lame(c.zirconia_young_modulus_pa, c.zirconia_poisson_ratio)
        lam, mu = lam0*E/c.zirconia_young_modulus_pa, mu0*E/c.zirconia_young_modulus_pa
        lf, mf = c.lame(c.fixture_young_modulus_pa, c.fixture_poisson_ratio)
        lam[fixture], mu[fixture], rho[fixture] = lf, mf, c.fixture_density_kg_m3
        lv, mv = c.lame(c.void_proxy_young_modulus_pa, c.void_proxy_poisson_ratio)
        lam[void], mu[void], rho[void] = lv, mv, c.void_proxy_density_kg_m3
        damp = np.full(self.shape, c.material_damping_per_s)
        damp[fixture], damp[void] = c.fixture_damping_per_s, c.void_damping_per_s
        edge = np.minimum.reduce(np.meshgrid(
            *[np.minimum(np.arange(n), np.arange(n)[::-1]) for n in self.shape],
            indexing="ij"))
        sponge = np.clip((2-edge)/2, 0, 1)
        damp += c.sponge_strength_per_s*sponge**2
        return rho, lam, mu, damp, solid

    def _grad(self, a, axis):
        return np.gradient(a, self.cfg.dx_m, axis=axis, edge_order=1)

    def _div_stress(self, u):
        ux, uy, uz = u
        g = [[self._grad(v, a) for a in range(3)] for v in (ux, uy, uz)]
        (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = g
        l, m = self.lam, self.mu
        sxx = (l+2*m)*xx + l*(yy+zz)
        syy = (l+2*m)*yy + l*(xx+zz)
        szz = (l+2*m)*zz + l*(xx+yy)
        sxy, sxz, syz = m*(xy+yx), m*(xz+zx), m*(yz+zy)
        return np.stack((self._grad(sxx,0)+self._grad(sxy,1)+self._grad(sxz,2),
                         self._grad(sxy,0)+self._grad(syy,1)+self._grad(syz,2),
                         self._grad(sxz,0)+self._grad(syz,1)+self._grad(szz,2)))

    def _source(self, point, kind, rng, normal=None):
        idx = self._nearest(point)
        if not self.solid[idx]:
            raise ValueError("Source lies outside remaining solid")
        grids = np.meshgrid(*self.axes, indexing="ij")
        r2 = sum(((g-v)*1e-3)**2 for g, v in zip(grids, point))
        phi = np.exp(-r2/(2*(0.85*self.cfg.dx_m)**2))*self.solid
        phi /= np.sum(phi)*self.cfg.dx_m**3 + 1e-30
        force = np.zeros((3,)+self.shape)
        if kind == "internal_crack":
            n = rng.normal(size=3) if normal is None else np.asarray(normal, float)
            n /= np.linalg.norm(n)+1e-30
            M = 1e-4*((self.lam[idx]/(self.lam[idx]+2*self.mu[idx]))*np.eye(3)
                      +(2*self.mu[idx]/(self.lam[idx]+2*self.mu[idx]))*np.outer(n,n))
            grad = np.stack([self._grad(phi, a) for a in range(3)])
            for i in range(3):
                for j in range(3):
                    force[i] -= M[i,j]*grad[j]
        else:
            direction = np.array([0.2,0.3,0.93]) if kind == "tool_contact" else np.array([1.0,0.15,0.05])
            direction += 0.15*rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            force = 1e-3*direction[:,None,None,None]*phi
        return force

    def simulate(self, point_mm, event_class, rng=None, crack_normal=None):
        rng = self.rng if rng is None else rng
        if event_class not in EVENT_CLASSES:
            raise ValueError(f"Unknown event class: {event_class}")
        force = self._source(point_mm, event_class, rng, crack_normal)
        c, dt, nsub = self.cfg, self.cfg.dt_s, self.cfg.dt_substeps
        nt = c.n_samples*nsub
        t = np.arange(nt)*dt
        f = c.source_frequency_hz*rng.uniform(0.94,1.06)
        tau = t-2.5/f
        q = np.pi*f*tau
        if event_class == "internal_crack":
            wave = (1-2*q*q)*np.exp(-q*q)
        elif event_class == "tool_contact":
            wave = np.exp(-0.5*(tau/(2/f))**2)*(
                np.sin(2*np.pi*f*tau)+0.22*np.sin(2*np.pi*1.6*f*tau+0.3))
        else:
            active = (t >= 2.5/f) & (t <= 10.5/f)
            env = np.zeros_like(t)
            env[active] = np.exp(-(t[active]-2.5/f)*f/7)
            wave = env*(0.65*np.sin(2*np.pi*0.72*f*tau)+0.35*np.sin(2*np.pi*1.45*f*tau))
        u = np.zeros((3,)+self.shape)
        prev = np.zeros_like(u)
        out = np.zeros((len(self.sensors),3,c.n_samples), dtype=np.float32)
        for k, amp in enumerate(wave):
            acc = self._div_stress(u)/self.rho + force/self.rho*amp
            nxt = (2*u-(1-0.5*self.damp*dt)*prev+dt*dt*acc)/(1+0.5*self.damp*dt)
            prev, u = u, nxt
            if k % nsub == nsub-1:
                j = k//nsub
                for s, (ix,iy,iz) in enumerate(self.sensors):
                    out[s,:,j] = u[:,ix,iy,iz]
        peak = np.max(np.abs(out))
        if peak > 1e-30:
            out /= peak
        out *= rng.uniform(0.75,1.15)
        out += rng.normal(0,c.noise_std,out.shape)
        if not np.isfinite(out).all():
            raise FloatingPointError("Non-finite elastic response; inspect CFL/material settings")
        return out


def generate_elastic_dataset(samples_per_class, config=None, seed=2026):
    if samples_per_class < 1:
        raise ValueError("samples_per_class must be positive")
    c = config or ElasticConfig(seed=seed)
    rng = np.random.default_rng(seed)
    signals, rows = [], []
    for name in EVENT_CLASSES:
        for _ in range(samples_per_class):
            progress = float(rng.uniform(5,c.length_mm-5))
            stock = RemainingStock(length_mm=c.length_mm, width_mm=c.width_mm,
                                   height_mm=c.height_mm)
            stock.advance(progress)
            tool = stock.tool_contact_position(progress)
            if name == "internal_crack":
                point = np.array([rng.uniform(5,c.length_mm-5),
                                  rng.uniform(5,c.width_mm-5),
                                  rng.uniform(2,min(4.2,c.height_mm-1))])
            else:
                point = np.array([tool[0],tool[1],max(1.0,stock.pocket_floor_z_mm-2.0)])
            erng = np.random.default_rng(int(rng.integers(0,2**32-1)))
            solver = ElasticWaveFDTD(stock,c,erng)
            normal = rng.normal(size=3) if name == "internal_crack" else None
            signals.append(solver.simulate(point,name,erng,normal))
            rows.append({"event_id":len(rows),"event_class":name,
                         "class_id":CLASS_TO_ID[name],
                         "source_x_mm":float(point[0]),"source_y_mm":float(point[1]),
                         "source_z_mm":float(point[2]),
                         "source_x_norm":float(point[0]/c.length_mm),
                         "source_y_norm":float(point[1]/c.width_mm),
                         "source_z_norm":float(point[2]/c.height_mm),
                         "toolpath_x_norm":float(tool[0]/c.length_mm),
                         "toolpath_y_norm":float(tool[1]/c.width_mm),
                         "toolpath_z_norm":float(tool[2]/c.height_mm),
                         "simulation_only":True})
    return np.stack(signals), pd.DataFrame(rows), c


def extract_elastic_features(signals):
    x = np.asarray(signals,float)
    if x.ndim != 4 or x.shape[2] != 3:
        raise ValueError("Expected [events,sensors,3 components,samples]")
    eps = 1e-12
    rms = np.sqrt(np.mean(x*x,axis=-1))
    peak = np.max(np.abs(x),axis=-1)
    peak_t = np.argmax(np.abs(x),axis=-1)/max(x.shape[-1]-1,1)
    spec = np.abs(np.fft.rfft(x,axis=-1))
    freq = np.fft.rfftfreq(x.shape[-1])
    centroid = np.sum(spec*freq,axis=-1)/(np.sum(spec,axis=-1)+eps)
    comp = np.sum(x*x,axis=(1,3))
    comp = comp/(np.sum(comp,axis=1,keepdims=True)+eps)
    sen = np.sum(x*x,axis=(2,3))
    sen = sen/(np.sum(sen,axis=1,keepdims=True)+eps)
    return np.concatenate((np.log(rms.reshape(len(x),-1)+eps),
                           peak.reshape(len(x),-1),peak_t.reshape(len(x),-1),
                           centroid.reshape(len(x),-1),comp,sen),axis=1).astype(np.float32)
