# Computational methodology and assumptions

## 1. Study scope and evidence boundary

This project is a **synthetic-only computational study**. It generates acoustic-emission-like waveforms, source locations, toolpath stages and labels. It does not use measured zirconia milling recordings and does not claim physical experiments on a milling machine, AE sensors, micro-CT, SEM or dental restorations.

The current acoustic model is a simplified ray/attenuation surrogate. It is not a finite-element solution of the elastic wave equation and has not been validated against an actual zirconia blank, fixture, sensor or mill.

## 2. Remaining-stock geometry

A voxelised rectangular stock model is updated along an illustrative single-lane pocket toolpath. At each simulated stage, voxels in the tool-removal region are marked as removed. The geometry is used to constrain candidate internal-source locations and to estimate a sampled ray/void fraction between a candidate source and each virtual sensor.

This is an educational stock-state proxy, not a production CAD/CAM stock simulator.

## 3. Synthetic acoustic forward model

For source position (r), sensor position (s_i), wave speed (c), and sampled removed-material fraction (v_i), the travel time is approximated as

[
	au_i = rac{|s_i-r|_2}{c}+eta v_i.
]

Signal amplitude is approximated by

[
A_i = d_i^{-1/2}exp(-alpha d_i)exp(-gamma v_i),
]

where (d_i=|s_i-r|_2). The parameter (eta) is a delay penalty, while (alpha) and (gamma) control attenuation. All values are illustrative simulation assumptions.

Each event is represented by a class-parameterised damped sinusoidal transient. Tool-contact, internal-crack and chatter classes use different illustrative frequency, decay and modulation ranges. Sensor-specific arrival delays and gains are applied, followed by fixture-like sinusoidal interference and additive Gaussian noise.

## 4. Event classification

Features include per-sensor RMS, peak amplitude, crest factor, dominant frequency, spectral centroid, spectral entropy and energy, plus pairwise onset-sample differences. Random Forest, Extra Trees, Histogram Gradient Boosting and scaled Logistic Regression are compared on a stratified held-out synthetic event split. An ablation compares AE-only features with AE features augmented by toolpath coordinates and simulated stock-removal progress.

The class labels come directly from the simulator. They are not verified by independent crack inspection.

## 5. 3D waveform-coherence localisation

For each candidate source location, the forward model predicts relative sensor delays. The recorded synthetic channels are shifted according to those delays and compared using normalised inter-channel waveform coherence. A median across active sensor pairs is used as the objective. The candidate location with the highest aggregate coherence is selected by a coarse-to-fine spatial search.

This is an inverse problem under a simplified model. The synthetic signal generator and inverse solver share important assumptions, creating an inverse-crime risk. Localisation error therefore measures internal consistency of the synthetic method, not expected real-world accuracy.

A source-exclusion region around the milling toolpath can be applied when evaluating internal-source hypotheses. Its radius is a user-defined simulation prior; it is not a validated physical crack-distance threshold.

## 6. Dual-hypothesis source attribution

The tool-contact hypothesis evaluates coherence for candidate source points close to the current tool-contact position. The internal-source hypothesis evaluates coherence at the estimated subsurface source position. The difference between these scores is compared with a fixed ambiguity threshold.

The score margin is not a calibrated probability. The system can return an ambiguous decision when the hypotheses are insufficiently separated. The internal source position supplied to this comparison is itself estimated by the synthetic inversion.

## 7. Temporal source attribution

For a sequence of source estimates (z_t) and toolpath positions (p_t), two models are compared:

- Tool-contact model: (z_t-p_t) remains near a constant spatial offset, with heavy-tailed residuals.
- Internal-source model: successive (z_t) positions follow a slowly evolving random walk, with heavy-tailed innovations.

Student-t log scores are normalised for a model-relative score comparison. A Kalman random-walk smoother provides a smoothed trajectory and local covariance-based spread. Normalised scores are not calibrated posterior probabilities unless their likelihood assumptions are empirically calibrated.

## 8. Sensor-subset sensitivity

The optional leave-one-sensor-out diagnostic repeats the waveform-coherence inversion after omitting each virtual sensor while retaining at least four sensors. The coordinate spread, covariance of estimates, and distances from the full-array estimate are reported.

This is a sensor-leverage sensitivity diagnostic only. It is not a calibrated confidence interval or a guarantee of spatial uncertainty coverage.

Run it after generating a synthetic dataset:

```bash
python scripts/run_sensor_sensitivity.py --input research_outputs_v2 --events 3
```

## 9. Robustness studies

The v2 experiment includes synthetic perturbations for:
- wave-speed mismatch,
- increased additive noise,
- increased attenuation,
- one virtual sensor omitted,
- stale versus updated stock geometry,
- trajectory observation noise,
- internal-source trajectory drift.

The localisation perturbations modify the synthetic forward generator or the inverse configuration. The trajectory-noise sweep directly generates source trajectories with injected coordinate noise and is not a model of measured AE-derived tracks.

Mean, median and 90th-percentile localisation errors are retained to expose outliers.

## 10. Validation boundaries and next technical work

- All signals, labels, geometries and source coordinates are synthetic.
- No experimental noise distribution has been measured for the intended dental milling system.
- The geometry update is a voxelised single-lane pocket, not a production CAD/CAM simulator.
- The acoustic model omits elastic wave modes, anisotropy, mode conversion, realistic boundaries, couplant effects, sensor response, holder transfer functions, and calibrated material microstructure.
- The forward generator and inverse model share assumptions; independent forward-model validation is required to reduce inverse-crime risk.
- Sensor-subset spread and model score margins are diagnostics, not calibrated confidence or probability.
- Results do not establish patent novelty, inventive step, safety, clinical utility, industrial performance or freedom to operate.

A credible next scientific validation stage would replace the ray surrogate with a validated 3D elastic-wave FEM or measured Green's-function model, then compare against actual zirconia milling signals and independently confirmed crack ground truth.


## 11. Independent scalar-acoustic FDTD forward model

A separate forward model is provided in `fdtd_forward.py` to reduce reliance on the ray simulator's own assumptions. It advances a scalar pressure-like field (u) using a heterogeneous wave equation:

[
\frac{\partial^2 u}{\partial t^2}
+2\sigma(\mathbf{x})\frac{\partial u}{\partial t}
=
\nabla\cdot\left(c^2(\mathbf{x})\nabla u\right)+s(\mathbf{x},t).
]

The implementation uses a conservative face-flux approximation for the spatial divergence, an explicit second-order time update, and an exterior damping sponge. The computational domain includes three distinct regions: a heterogeneous blank, a slower/high-loss removed-stock region, and a simplified fixture medium outside the blank. The sensor coordinates/order match the ray-model configuration.

The internal time step is selected from a 3D CFL condition:

[
\mathrm{CFL}=\frac{c_{\max}\Delta t}{\Delta x}\sqrt{3}<1.
]

The default configuration uses a target CFL of 0.40. The solver samples the field at the configured sensor nodes at the requested output sampling rate.

The event source functions intentionally differ from those in the ray model: a Ricker-like impulse represents the internal-crack class, a Gaussian-windowed burst represents tool contact, and a decaying amplitude-modulated signal represents chatter. These are class-specific simulation sources, not experimentally established AE source signatures.

### Cross-forward-model generalisation protocol

1. Generate labelled training events using the ray/attenuation surrogate.
2. Train a Random Forest event classifier and an Extra Trees 3D coordinate regressor using only ray-model data.
3. Hold out a stratified subset of ray-generated events for an in-domain reference.
4. Generate independent FDTD test datasets using the same nominal sensor coordinate/order but a different propagation equation and material/fixture representation.
5. Evaluate transfer under nominal FDTD settings, doubled additive noise, an 8% wave-speed shift, and doubled spatial heterogeneity.
6. Apply the ray-trained coordinate regressor to the FDTD internal-source events.
7. Optionally apply the ray waveform inverse to a small FDTD subset as a deliberate model-mismatch test.

The script writes per-domain classification reports, confusion matrices, coordinate errors, CSV summaries, and plots:

```bash
python scripts/run_independent_validation.py --ray-samples 600 --fdtd-per-class 6
```

### Preliminary example run

A small local run used 600 ray-generated training events and 6 FDTD test events per class per condition (18 test events per FDTD condition). The ray-model held-out macro-F1 was approximately 0.967. FDTD cross-model macro-F1 ranged approximately 0.349–0.556 across the four tested conditions. The ray-trained coordinate regressor had mean Euclidean errors of approximately 12.7–16.4 mm on the FDTD crack-source samples (6 crack samples per condition).

These small-sample values are included to expose the domain gap. They are not stable performance estimates and must not be presented as real zirconia milling accuracy.

### FDTD model limitations

- It solves a scalar acoustic surrogate, not the full vector elastic wave equation in a solid.
- It assumes illustrative uniform density and does not model zirconia anisotropy, phase composition, porosity, residual stress, grain boundaries, mode conversion, or fracture mechanics.
- The fixture and removed-stock acoustic properties are assumed, not measured.
- The spatial grid is coarse (default 2 mm), so source position and geometry are quantised.
- The signal source functions are synthetic prototypes, not crack-source measurements.
- The FDTD generator is independent of the ray forward model, but both remain synthetic abstractions of a real milling system.
- Cross-simulator transfer is a model generalisation check, not physical validation.

## 12. Three-component heterogeneous elastic-wave prototype

A separate research prototype is implemented in src/dental_ae/elastic_fdtd.py. It advances a vector displacement field u=(ux,uy,uz) with the isotropic linear-elastic equation:

    rho(x) u_tt = div(sigma) - rho(x) eta(x) u_t + f(x,t)
    sigma = lambda(x) tr(epsilon) I + 2 mu(x) epsilon
    epsilon = 0.5 (grad(u) + grad(u)^T)

This allows coupled displacement components and longitudinal and shear responses in an isotropic effective medium. It does not represent anisotropic grain-scale tetragonal zirconia or explicitly resolve phase transformation, porosity, residual stress, fracture process zones or grain boundaries.

### 12.1 Material baseline

The default material inputs use the room-temperature Y-TZP reference row in the [NIST Ceramics Data Portal](https://srdata.nist.gov/CeramicDataPortal/Elasticity/ZrO2tY): density 6.03 g/cm³, Young's modulus 211 GPa, and Poisson's ratio 0.312. The code converts units to SI and derives Lamé parameters:

    mu = E / (2(1+nu))
    lambda = E nu / ((1+nu)(1-2nu))

and isotropic wave speeds:

    cP = sqrt((lambda+2mu)/rho)
    cS = sqrt(mu/rho)

For the default parameter set, these derived speeds are approximately 6.99 km/s and 3.65 km/s, respectively. They are model calculations based on database reference inputs, not measured wave speeds for the target dental blank. Exact blank composition, phase fraction, microstructure, porosity, sintering state and temperature may change effective properties.

### 12.2 Heterogeneity, geometry, and source forcing

A smooth random field perturbs local effective stiffness and density. The remaining-stock occupancy mask is mapped to the wave grid. The surrounding fixture has an illustrative polymer-like isotropic material proxy. Removed-stock cells are currently represented using a strongly damped low-impedance solid proxy. This is not a correct air cavity, free-surface or traction-free crack boundary. Interface stress continuity and reflection coefficients are not verified.

An internal crack is represented by a spatially smoothed tensile moment-tensor source whose orientation depends on a sampled crack-plane normal. This creates a directional radiation surrogate with both dilatational and transverse displacement components. Contact and chatter use distinct directional body-force-like source terms and pulse families. None of these sources are calibrated to measured acoustic-emission signatures or derived from a fracture-mechanics calculation.

The solver records all three displacement components at each virtual receiver. The current receivers are ideal point samples; piezoelectric transduction, sensor orientation, couplant, holder transfer functions, analogue front-end, triggering and digitisation response are not modelled.

### 12.3 Independent material/geometry training and testing

Run:

    python scripts/run_elastic_validation.py --train-per-class 4 --test-per-class 3 --seed 2026

The validation creates independent training and test random streams over four domains: reference Y-TZP, lower-modulus/density-shifted material, wider blank geometry, and compact geometry with a material shift. It compares a reference-only Random Forest / Extra Trees baseline against the same model family trained across all synthetic training domains. Test waveforms use separate random seeds and are not used for model fitting. Outputs include JSON and CSV metrics and three plots: classification generalisation, localisation error, and uncertainty-spread coverage.

Coordinate regression is evaluated only on the synthetic internal-crack class and reports Euclidean error in millimetres. Per-tree prediction quantiles (5th–95th percentile) and empirical coverage are reported as a heuristic ensemble-spread diagnostic. Random Forest / Extra Trees members are correlated and their spread is not automatically a calibrated predictive interval. Small pilot sample sizes are for execution and pipeline checks only; increase sample counts and repeat seeds before making simulator-level conclusions.

### 12.4 Verification boundary and open tests

The present solver is a collocated-grid, explicit finite-difference prototype. The CFL condition selects an internal time step, but a CFL check alone does not establish numerical accuracy. Before scientific interpretation, the model still requires:

1. Homogeneous-medium P and S wave arrival-time and polarisation checks against analytical solutions.
2. Grid-spacing and time-step convergence for arrival, amplitude and energy metrics.
3. Comparison with a verified staggered-grid elastic FDTD or finite-element benchmark, including interface reflections.
4. Better physical boundary treatment for milled/removed regions and the actual holder.
5. Material, attenuation and sensor-response calibration for the exact dental zirconia blank.
6. Physical zirconia milling experiments with independently verified crack ground truth.

No real specimen, sensor, milling machine, micro-CT or SEM result is represented here. All current plots and metrics are synthetic-only computational results.

## 13. Homogeneous P/S verification and independent staggered-grid reference

Run the verification suite:

    python scripts/run_elastic_verification.py --output elastic_verification --seed 2026

### 13.1 3-D collocated plane-wave operator check

The heterogeneous fields are replaced by constant isotropic Y-TZP reference properties and zero damping. For a plane wave travelling along x with wavenumber k, the test evaluates the actual 3-D collocated stress-divergence operator on:
- a longitudinal P mode, with displacement parallel to x;
- a transverse S mode, with displacement parallel to y.

For the current composition of centred first derivatives, the expected discrete wavenumber is:

    k_h = sin(k*dx)/dx

and the discrete phase speed is:

    c_h = c * sin(k*dx)/(k*dx)

The measured Rayleigh quotient of the numerical acceleration operator is compared with this discrete symbol and with the continuum P/S speeds. Observed spatial error order is estimated between successive grid spacings. Cross-polarisation leakage is also measured away from the outer grid boundary. A 20 mm plane-wave travel-time estimate is exported using the measured operator phase speed. This is an operator/dispersion check; it is not a source-triggered first-arrival measurement.

### 13.2 Independent 1-D staggered velocity-stress reference

A second implementation uses a separate periodic 1-D first-order velocity-stress formulation. Stress is placed at integer grid nodes and velocity at half nodes, with the conventional leapfrog time staggering. P and S modes use their corresponding isotropic moduli:

    M_P = lambda + 2*mu
    M_S = mu

The reference tests a plane wave over one quarter period, when the exact continuum displacement is zero, and measures the numerical residual displacement. It repeats the test at 1.0, 0.5 and 0.25 mm and estimates the observed convergence order. The staggered velocity-stress formulation is a standard elastic-wave numerical approach; the current reference is a compact 1-D implementation for verification rather than a full 3-D production solver.

The script writes:
- `collocated_plane_wave_checks.csv`: P/S speed, discrete-symbol error, observed spatial order, polarisation leakage and 20 mm travel-time comparisons;
- `staggered_grid_reference_checks.csv`: CFL, phase-speed and quarter-period displacement errors;
- `elastic_verification.json`: parameters, results and verification limits;
- convergence PNG plots for collocated and staggered P/S modes.

### 13.3 What this verification does not establish

The tests verify homogeneous plane-wave behaviour and the expected convergence trend of the independent 1-D reference. They do not yet show that the complete 3-D heterogeneous model correctly handles:
- P-to-S and S-to-P mode conversion at zirconia/fixture/void interfaces;
- traction-free milled boundaries or internal crack faces;
- reflection/transmission coefficients at material discontinuities;
- stable energy behaviour in a heterogeneous 3-D domain;
- real sensor coupling, attenuation or measured zirconia crack source signatures.

The next step is a controlled full-3D comparison against a trusted staggered-grid elastic FDTD or finite-element model with matched geometry and material data, followed by interface reflection/mode-conversion tests. The current verification is numerical only and does not constitute physical validation.

### 13.3 Fixed-grid time-step convergence

A separate temporal refinement check holds the collocated grid spacing fixed at 0.5 mm and uses the spatially discrete plane-wave frequency for each P/S mode. It applies the same undamped second-order recurrence used by the 3-D solver:

    u[n+1] = 2 u[n] - u[n-1] - dt^2 omega_h^2 u[n]

The test reduces the target 3-D CFL from 0.4 to 0.2 to 0.1 while holding the spatial operator/eigenfrequency constant. It measures residual displacement at one quarter of the spatially discrete period and reports observed time-error order. This isolates time-integration error from spatial dispersion.

The additional output is `collocated_time_step_checks.csv`, with a corresponding `collocated_time_step_convergence.png` plot. This is a single homogeneous eigenmode verification, not a substitute for time-step stability/energy checks in a heterogeneous 3-D domain.

## 14. 3-D staggered-grid interface, conversion and free-surface checks

A second, independent-in-repository implementation is added in `src/dental_ae/staggered_elastic_reference.py`. It uses a first-order velocity-stress formulation with normal stresses at cell centres, particle velocities at faces, and shear stresses at edges. This is the standard spatial-staggering idea used in elastic velocity-stress finite differences (Virieux, 1986; Graves, 1996). The present code is a compact research reference, not an external validated solver.

### 14.1 Discrete equations and material interfaces

For isotropic elasticity:

    rho * dv/dt = div(sigma)
    d(sigma)/dt = lambda * tr(epsilon_dot) * I + 2*mu*epsilon_dot
    epsilon_dot = 0.5 * (grad(v) + grad(v)^T)

The solver places each component at its natural staggered location. Face densities are averaged from adjacent cells. Shear moduli at edge locations use harmonic averaging over the surrounding cells, reducing the most direct bias at a discontinuous interface. The time step is recomputed using the fastest P-wave speed present after material assignment and a conservative 3-D CFL target.

The current verification uses two isotropic, homogeneous half-spaces joined at a flat welded interface. This provides a controlled test of reflected and transmitted waves; it is not a representation of a real zirconia/fixture/free-surface geometry.

### 14.2 Normal-incidence reflection and transmission

For normal incidence, particle-velocity amplitudes follow the impedance relations:

    Zp = rho * cp
    Rv = (Z1-Z2)/(Z1+Z2)
    Tv = 2*Z1/(Z1+Z2)

The experiment launches a finite P or SV plane-wave packet from the first material. It records velocity before and after the interface and compares measured pulse amplitudes with the analytic coefficients. A homogeneous-material run is used as the unreflected baseline at the left receiver and the unimpeded amplitude reference at the right receiver. The returned coefficient errors and time-window choices are recorded in the JSON/CSV report.

### 14.3 Oblique P-SV conversion

The analytic reference solves continuity of the two displacement components and the two interface traction components (sigma_xx and sigma_xz) for reflected P, reflected SV, transmitted P and transmitted SV amplitudes. Complex vertical wavenumbers are retained where a branch is evanescent. This gives an independent Zoeppritz-style interface solution for P-incidence and SV-incidence.

The 3-D staggered experiment launches oblique Gaussian-windowed P and SV packets. It measures divergence and y-curl field-energy proxies in regions to either side of the interface, and compares the two-material result with a homogeneous control. A rise in curl content under P incidence is evidence of shear-mode generation; a rise in divergence content under SV incidence is evidence of P-mode generation. These are field-content diagnostics, not a quantitative P/S energy-flux decomposition and not a direct coefficient match to the monochromatic Zoeppritz solution.

### 14.4 Flat traction-free surface and energy

With `free_surface_top=True`, the top boundary uses an odd ghost-stress extension for the normal traction and enforces zero xz/yz shear traction at the top face. A vertically incident SH packet is used to measure the reflected particle-velocity amplitude; the ideal free-surface magnitude is unity. The code also records the discrete kinetic-plus-elastic energy during the run.

This is a flat planar free surface only. It is not yet the high-order stress-free treatment required for irregular 3-D milled cavities or crack faces. It does not establish stability for all heterogeneous media, and the energy diagnostic should be followed by grid/time convergence and comparison with a full-3D reference implementation.

### 14.5 Reproducibility and interpretation

Run:

    python scripts/run_elastic_interface_verification.py --output elastic_interface_verification

Outputs:
- `elastic_interface_verification.json`: configuration, measured results and limitations;
- `normal_interface_free_surface_metrics.csv`: measured reflection/transmission and free-surface metrics;
- `mode_conversion_metrics.csv`: interface versus homogeneous-control divergence/curl proxies;
- `mode_conversion_diagnostic.png`: visual comparison of the conversion proxies.

The solver is not a third-party trusted FDTD code. The current result is an independent numerical implementation plus analytical boundary-condition checks. Before treating it as a validation reference, compare its full 3-D wavefields against a mature code such as a validated staggered-grid package or FEM solver using matched material fields, source definitions, boundaries and receiver locations. Continue to label all present results synthetic/numerical; they are not experimental zirconia milling results.

### 14.6 Numerical-method references

- Virieux, J. (1986). “P-SV wave propagation in heterogeneous media: velocity-stress finite-difference method.” *Geophysics*, 51(4), 889–901. DOI: 10.1190/1.1442147.
- Graves, R. W. (1996). “Simulating seismic wave propagation in 3D elastic media using staggered-grid finite differences.” *Bulletin of the Seismological Society of America*, 86(4), 1091–1106. DOI: 10.1785/bssa0860041091.
- Robertsson, J. O. A. (1996). “A numerical free-surface condition for elastic/viscoelastic finite-difference modeling in the presence of topography.” *Geophysics*, 61(6), 1921–1934. DOI: 10.1190/1.1444107.

### 14.6 Direct homogeneous operator-dispersion comparison

The benchmark computes the actual homogeneous P- and S-mode phase speed implied by each spatial operator at identical wavelengths and grid spacings. The collocated displacement operator uses its centred-gradient symbol, while the staggered velocity-stress operator uses the half-grid first-derivative symbol. For the latter:

    k_stag = 2*sin(k*dx/2)/dx
    c_stag = c * k_stag/k

The 3-D staggered momentum operator is evaluated directly using a sampled plane-wave stress field and a Rayleigh quotient at the velocity locations. The resulting speed is compared with both the staggered discrete symbol and the continuum speed. The comparison CSV and plot show collocated and staggered dispersion errors side by side. This is a matched homogeneous spatial-operator comparison; it is not a full transient 3-D heterogeneous wavefield comparison to an external reference package.

The interface experiment now uses a physically fixed source/interface/receiver layout while refining its normal-incidence grid from 1.0 mm in the unit-test case to 0.5 mm in the recorded full experiment. P and SV results report measured reflection and transmission coefficients and their absolute difference from the analytic impedance values. The finite-packet transmission amplitude remains a sensitive diagnostic because source bandwidth, finite receiver windows and grid dispersion affect peak-amplitude ratios.

## 15. Third-party full-3D elastic reference: Deepwave

The repository now has an optional external comparison using Deepwave's 3-D isotropic elastic propagator. Deepwave implements a staggered velocity-stress formulation and provides PML absorbing boundaries and a free-surface treatment using vacuum cells (zero buoyancy, lambda and mu), as described in its current API documentation. The source locations are ordered by the 3-D model dimensions `[z,y,x]`; recorded velocity components are returned as named receiver fields.

Install CPU PyTorch and Deepwave 0.1.1:

    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install deepwave==0.1.1

Run:

    python scripts/run_deepwave_reference.py --output deepwave_reference

### 15.1 Two-layer normal-incidence P-wave case

The benchmark builds two isotropic material layers using the same room-temperature Y-TZP reference baseline and a deliberate density/modulus contrast. A finite planar array of synchronous x-directed force sources launches a narrow-band, approximately normal-incidence packet. x-velocity receivers sit on both sides of the planar interface. A homogeneous run with identical source and geometry is used as a direct-wave baseline. The reflected trace is isolated by subtracting that homogeneous baseline, and peak amplitudes are measured in predicted arrival windows. Measured particle-velocity reflection and transmission are compared against analytic normal-incidence impedance coefficients.

The model uses a 3-D grid ordered [z,y,x], PML on all outer faces, and a 4th-order spatial stencil. The exact version, run-info internal timestep, material values, locations, traces and coefficient errors are exported.

### 15.2 Flat free-surface SH reflection

A separate model sets the first z layers to vacuum by setting lambda, mu and buoyancy to zero, and disables the PML on that top face. This invokes Deepwave's improved-vacuum free-surface method. A finite x-force plane-source aperture launches an approximately vertically travelling SH packet; x-velocity is recorded at a receiver below the surface. The measured incident and reflected peak ratio is compared with the ideal unit-magnitude free-surface reflection.

### 15.3 What the external benchmark proves—and does not prove

Deepwave is a third-party, independently maintained solver, so this gives a meaningful implementation-independent check beyond the in-repo staggered solver. However, the comparison currently covers idealised planar layers and a flat surface only. Peak ratios from finite-aperture pulses are affected by the source aperture, wavelet bandwidth, grid dispersion and receiver-window selection. No claim is made that these are physical AE or crack results.

Still outstanding are external 3-D oblique P/SV mode-conversion trace decomposition against Zoeppritz predictions, a curved/topographic milled cavity benchmark, actual remaining-stock geometry, heterogeneous grain-scale zirconia, and physical sensor/fixture coupling. All reported cases remain synthetic numerical experiments.

Reference: Deepwave project and elastic API documentation, version 0.1.1 (MIT-licensed; PyPI release 2026-12-11). Its documentation identifies the elastic propagator as a stable API and describes staggered velocity-stress outputs, C-PML and vacuum-based free surfaces.

### 15.4 Matched initial-wavefield receiver-trace comparison

A third experiment constructs a single two-layer model and initial P or SV packet in the in-repository staggered solver, exports all nine staggered velocity/stress fields, and passes those exact arrays and the transposed material fields into Deepwave's `initial_state` interface. Both solvers then advance the same nominal initial-value problem and record the relevant velocity component at receivers on each side of the interface. P and SV runs are long enough for the slower SV packet to reach the downstream receiver.

Metrics are evaluated in a predicted first-arrival gate for each mode/receiver, not over the full record. The JSON/CSV outputs give relative L2 error, zero-lag correlation, best correlation over a bounded integer-sample lag, each solver's timestep/CFL information, and an explicit agreement status. The status is diagnostic only: mismatches are retained and mean that the in-repository staggered scheme has **not** yet been shown to reproduce the independent solver at the receiver.

The free-surface test uses a 31-by-31 finite x-force aperture to reduce lateral diffraction compared with a small point-like patch. Even this is a finite-aperture packet, not an infinite plane wave; the reflection ratio is therefore reported as measured, alongside the ideal unit-magnitude SH coefficient, and is not forced to equal one.

These cross-checks are still limited to idealised planar interfaces and flat surfaces. They do not validate the original displacement-grid solver against an external model on a realistic 3-D dental milling stock geometry, nor do they model fracture-generated AE, anisotropic zirconia, sensors, the fixture, or microstructure. Any mismatch is a result to investigate before advancing a validation claim.

### 15.5 Spatial staggering and coordinate-origin reconciliation

The local reference stores x-face fields at the integer x coordinate while Deepwave's documented convention stores the x-directed velocity and x-oriented shear stress at a half-grid x coordinate relative to the normal-stress node origin. Before passing the local state into Deepwave, the benchmark shifts `vx_0`, `sigmaxy_0` and `sigmaxz_0` by one integer index toward negative Deepwave x, zero-fills the unused final column, and adjusts the x-velocity receiver locations by one cell. The z-velocity receiver locations remain at the same x index. This mapping is implemented in `align_inrepo_staggered_state_to_deepwave` and has a deterministic array-ramp regression test. It is an index reconciliation for the current code conventions; exact discrete equivalence still needs to be established from full wavefield agreement.

### 14.7 Heterogeneous interface energy stability

The interface verification runner now advances P and SV packets through the two-material domain while recording the discrete kinetic-plus-elastic energy at each step. The report includes maximum, minimum and final energy relative to the initial value, the effective CFL and a finite-history flag. This supplements (rather than replaces) the homogeneous periodic energy check and the flat-surface SH check. It is a boundedness diagnostic on this specific synthetic planar interface; it does not constitute a general stability proof for arbitrary heterogeneous or irregular domains.

### 14.8 Oblique packet initialization at staggered component locations

The oblique packet source initializer was corrected so that (v_x) is sampled on x-faces and z-cell-centres, whereas (v_z) is sampled on x-cell-centres and z-faces. Normal stresses continue to be evaluated at cell centres and (sigma_{xz}) at x/z edges. Using a single coordinate pair for both velocity components introduced a half-cell phase error for nonzero vertical wavenumber. A regression test now calculates the expected (v_x) and (v_z) values analytically for a nonzero (k_z) and compares them with the initialized arrays. The oblique P-to-SV and SV-to-P diagnostics are regenerated after this correction; previous numerical values are superseded.

### 15.6 External traction-free milled-slot surrogate

The Deepwave suite now includes a separate 3-D rectangular slot model in addition to the flat-top SH test. A flat reference model and a notched model use identical isotropic material properties, force source and receiver coordinates. In the notched case, a finite rectangular volume adjacent to the top vacuum layer is assigned zero lambda, zero shear modulus and zero buoyancy, creating free surfaces along the slot sides and floor using the improved-vacuum method. The slot has finite x length and y width, so the wavefield can diffract around its ends as well as beneath it.

The report stores x- and z-velocity receiver traces for upstream, downstream, below-slot and lateral-bypass receivers in both models. It compares peak amplitudes and peak-sample lag between the flat and slotted cases and checks every trace for finite values. This demonstrates that the external solver executes a 3-D free-surface geometry with a finite milled-slot surrogate; it is not an analytical traction error or a proof that the local in-repository solver supports arbitrary internal free boundaries. The latter still only has a flat top free-surface prototype. The slot shape is rectangular and synthetic, not derived from a dental milling toolpath or measured zirconia stock.

The state-transfer map is component-wise in all three dimensions: (v_x), (v_y), and (v_z) shift along x, y, and z respectively, while (sigma_{xy}), (sigma_{xz}), and (sigma_{yz}) shift along both axes on which each shear component is face-staggered. The final unused terminal face planes are zero-filled rather than periodically wrapped. A dedicated 3-D array-ramp test verifies each mapping. This is a coordinate-origin reconciliation, not proof of numerical equivalence; the independent trace metrics remain the acceptance evidence.

### 14.9 Corrected oblique conversion pilot results

The first CI run after correcting the oblique velocity-component staggering completed with 37 tests passing. In the 3-D two-layer pilot, the P-incidence converted-SV divergence/curl proxy was 0.027664 in the interface case versus 0.010497 in the homogeneous control (ratio 2.64). For SV incidence, the converted-P proxy was 0.016495 versus 0.006117 (ratio 2.70). The experiment therefore shows increased converted-mode field content in both directions for this configuration. These are not Zoeppritz amplitude or energy-flux coefficients: the metric is formed from spatial sums of squared divergence and curl fields in finite windows. It should be treated as qualitative numerical evidence pending component-wise receiver decomposition and an external oblique-interface comparison.

### 15.7 Component-specific receiver coordinates

Because the Deepwave velocity fields are offset half a cell along their own component axes, matched receiver locations must follow the recorded component. The P run reads (v_x), so its Deepwave x index is shifted one integer cell relative to the local negative-face convention. The SV run reads (v_z), so it shifts the Deepwave z index instead; its x index remains unchanged. This mapping is implemented in `staggered_receiver_index_to_deepwave` and has explicit P/SV regression tests. This corrects receiver placement, but it does not guarantee that the solver waveforms will agree.

The matched-wavefield comparator now respects Deepwave's reported internal timestep. If Deepwave subdivides the requested output interval, the local solver advances at `out.info.internal_dt` and records after exactly `out.info.step_ratio` local steps, matching Deepwave's output interval. Both internal and requested output steps are exported separately. This removes the earlier mismatch in which the local solver advanced once while Deepwave advanced multiple internal substeps. Receiver-trace differences after this correction are the relevant comparison evidence.

The matched-wavefield comparison retains the full x propagation path and source/interface/receiver indices but reduces the transverse y/z grid to 16×16. The packets are normally incident and uniform across y/z, so this changes computational cost without reducing the tested x travel path; Deepwave retains a four-cell PML on the transverse faces.

## 16. Voxelised internal free-surface prototype in the in-repository solver

The staggered reference solver now accepts a Boolean solid-cell mask. At a velocity face between solid and void, the normal-stress gradient uses an odd ghost extension: the stress in the ghost cell is the negative of the adjacent solid-centre stress, giving a doubled one-sided gradient and zero interpolated normal traction at the face. Face density is taken from the adjacent solid cell when only one side is solid; faces with two void neighbours have zero velocity update. Shear stresses are active only at edge locations for which all four adjacent cells are solid. Any shear edge touching a void cell is clamped to zero, enforcing zero tangential traction along the staircase boundary. Normal stresses in void cells are zero.

The material arrays remain positive in void cells for arithmetic stability; the geometric solid mask controls which fields are updated. This avoids divisions by zero but is not equivalent to a full fluid/air model. The energy diagnostic remains finite because stress is zero in void cells and void-only velocity faces are suppressed. This is a staircase, voxelised approximation to a traction-free boundary.

The new runner output `voxel_void_scattering_metrics.csv` compares a P-wave receiver trace with and without an internal rectangular void and records flat/void energy maxima/minima, finite-history flags, peak ratio, relative trace difference and the masked shear-traction residual. The normal traction is imposed by the ghost extension rather than independently measured at a stored face field; the reported residual therefore directly checks masked shear stress only.

This prototype should not be described as a general arbitrary-surface solver. It does not yet include cut-cell geometry, subcell boundary normals, high-order traction enforcement, curved cavity convergence, measured dental toolpaths, or calibrated zirconia/fixture/sensor response. The external Deepwave vacuum-slot benchmark remains a separate implementation-level cross-check.

### 16.1 Boundary-instability isolation geometries

The verification runner now compares three voxel masks at the same CFL and source settings: (i) a planar slab spanning the complete y-z cross-section, (ii) a two-face slot finite in x/y but spanning z, and (iii) the fully finite x/y/z rectangular cavity. This progression isolates the added geometric complexity of intersecting free surfaces and 3-D corners. The full-slot report includes energy ratios every 100 steps so the onset can be related to the incident packet reaching the void. The current evidence shows that the planar slab remains bounded while the fully finite cavity becomes unstable after the packet approaches the cavity; the two-face result is the next discriminator. No stability claim is extended from the slab to finite 3-D cavities.

### 16.2 Current energy-stability finding

The staged mask experiment distinguishes a stable one-normal planar slab from unstable intersecting-face geometries. The two-face slot (finite in x/y, spanning z) and the fully finite 3-D cavity both cross the 1.5× energy bound at approximately step 500. At 3,300 steps their maximum energy ratios are (1.78\times10^{67}) and (3.96\times10^{68}), respectively. The flat control remains near unity. A zero masked-shear residual is not sufficient evidence of a correct traction-free boundary; the unstable energy histories invalidate the finite-geometry receiver traces. The current mask implementation is therefore restricted to the planar-slab proof of concept and must not be used for finite milled cavities until the intersecting-face energy balance is corrected. The report exports planar slab, two-face and finite-slot metrics independently.

### 15.8 Latest Deepwave external-reference metrics

The completed Deepwave suite records the following synthetic numerical results:
- Normal-incidence two-layer interface: absolute particle-velocity reflection coefficient error 0.02280; transmission coefficient error 0.02799 relative to the analytic impedance solution.
- Flat traction-free SH surface: measured reflection amplitude ratio 0.6984 against the ideal unit-magnitude coefficient. The source is a finite aperture, so this remains a diffraction/time-window limited check and is not considered a close analytical match.
- Finite rectangular vacuum slot: all traces finite; slot/flat peak ratios across eight component/receiver channels are 0.547, 0.643, 0.900, 1.001, 0.958, 0.717, 0.858 and 0.559. Several positions therefore show appreciable geometry-dependent attenuation/scattering, while some remain close to the flat reference.

The matched initial-wavefield comparison now advances the local solver at Deepwave's reported internal timestep and records at the same output interval. The report confirms the internal timestep match, but the traces remain discrepant in both homogeneous and two-layer tests: best-lag relative L2 errors are 0.736–0.874 and best-lag correlations are 0.668–0.969. Some SV best lags reach the edge of the ±200-sample search interval, so a larger alignment window would be needed before more detailed interpretation. The report's overall status remains **NOT VALIDATED**. This mismatch means the in-repository staggered solver is not yet independently corroborated by Deepwave even on the matched initial-value cases.

### 16.3 Latest in-repository voxel-mask energy results

The exported staged-geometry report gives a clear distinction between parallel planar faces and intersecting faces:
- One-normal-direction planar slab: maximum energy 1.1259× initial, marked bounded for this configuration.
- Two-face slot (finite x/y, spanning z): maximum energy 1.778e67×; first checkpoint above 1.5× occurs at step 500.
- Fully finite x/y/z rectangular cavity: maximum energy 3.960e68×; first checkpoint above 1.5× occurs at step 500.

The masked shear-traction residual is zero by construction, but this does not ensure a stable traction-free discretisation. The exponential energy growth in intersecting-face cases invalidates their receiver traces. The current in-repository mask is therefore only a planar-slab proof of concept; the two-face and fully finite cavity configurations are explicitly **not validated**. A conservative, energy-stable treatment at intersecting free-surface edges is required before extending the method to actual milled surfaces.


### 16.4 Corrected staggered power pairing and intersecting-face cavity results

The unstable two-face and finite-slot energy histories were traced to the staggered (xy)-shear contribution to the (y)-momentum equation. The shear-strain update contains
[
g_{xy} = D_y v_x + D_x v_y.
]
The corresponding stress-divergence contribution must be the negative weighted adjoint of (D_x v_y). The previous (y)-momentum term used the opposite index orientation. It has been corrected to use the matching forward difference of (sigma_{xy}). The kinetic-energy diagnostic now weights velocity locations on a solid/void interface by their half-cell dual volumes; solid/solid faces retain unit weight and void/void faces zero weight.

A randomized-field semi-discrete power check was added for three mask geometries. The normalized residual
[
\epsilon_P =
\frac{|P_{\mathrm{kinetic}}+P_{\mathrm{elastic}}|}
{|P_{\mathrm{kinetic}}|+|P_{\mathrm{elastic}}|+10^{-30}}
]
was:
- Planar slab: 0.
- Two-face slot: (1.1047\times10^{-16}).
- Finite 3-D slot: (1.1990\times10^{-16}).

The residual is at floating-point round-off for these deterministic masks and random admissible fields. It verifies the spatial stress-divergence/strain-rate pairing; by itself it is not a global stability proof.

The 3,300-step propagation runner was repeated at 0.5 mm spacing and CFL 0.05. Maximum energy divided by initial energy was 1.00216 for the planar slab, 1.00109 for the two-face slot, and 1.00085 for the finite 3-D slot. The previously reported exponential energy growth is superseded by these corrected-run results. The scope is limited to these grid sizes, material values, mask geometries, initialization and time horizon.

### 16.5 Matched initial-field cavity comparison against Deepwave

A direct matched cavity comparison was added. The same initial nine-component staggered velocity/stress state, after the documented coordinate-origin re-indexing, and the same voxel mask/material fields are passed to Deepwave 0.1.1. The local solver is advanced using Deepwave's reported internal timestep and recorded at the same output interval. The synthetic model uses a 128×48×64 grid, 0.5 mm spacing, a rectangular open slot, an outer vacuum shell, one P-packet initial state and four receiver positions. Both (v_x) and (v_z) are compared, giving eight receiver/component cases.

All 16 receiver traces (eight local and eight Deepwave) were finite. Deepwave used an internal time step of 5.1654 ns and a step ratio of 2 for a 10.3308 ns output interval; the local solver was advanced at the same internal step (CFL 0.125). Best-lag diagnostic outcomes were:
- (v_x), upstream: relative L2 0.1674; correlation 0.9918.
- (v_x), downstream: 0.2055; 0.9885.
- (v_x), below slot: 0.1798; 0.9888.
- (v_x), lateral bypass: 0.5801; 0.9406 (**mismatch**).
- (v_z), upstream: 0.4141; 0.9324 (**mismatch**).
- (v_z), downstream: 0.1163; 0.99999.
- (v_z), below slot: 0.2134; 0.9864.
- (v_z), lateral bypass: 0.5816; 0.8903 (**mismatch**).

The thresholds used for a per-channel “good trace agreement” diagnostic are best-lag correlation ≥0.90 and best-lag relative L2 ≤0.30, with the temporal step matched. Five of eight channels meet both thresholds; three do not. Best-lag shifts are 7–28 output samples, while zero-lag first-arrival relative L2 errors range from 0.61 to 1.23. The aggregate result is therefore **NOT VALIDATED**. In particular, lag-optimised agreement should not be represented as zero-lag waveform agreement, and the three failed channels retain lateral/converted-wave boundary discrepancies.

The previously implemented matched homogeneous and planar two-layer comparisons also remain NOT VALIDATED (best-lag relative L2 errors 0.736–0.874). Remaining work is to reconcile time/coordinate conventions without post-hoc lag fitting, investigate the amplitude and converted-wave differences at the cavity's lateral bypass/upstream receivers, and repeat the comparison across grid refinement and alternative cavity orientations. None of these synthetic numerical comparisons validates physical AE, crack-source radiation, curved toolpaths, grain anisotropy, sensor coupling or milling specimens.
