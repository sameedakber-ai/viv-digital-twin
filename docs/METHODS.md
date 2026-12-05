# Methods

## 1. Problem and dimensionless groups

A rigid circular cylinder of diameter D sits in a uniform stream of speed U.
It is mounted on a linear spring of stiffness k (and an optional damper c) and
can move only across the stream, in y. The flow is two-dimensional and
laminar. The governing groups are:

- Reynolds number Re = U D / nu = 100 (nu: kinematic viscosity);
- mass ratio m* = m / (rho pi D^2 / 4) = 10 (m: structural mass per unit span,
  rho: fluid density);
- damping ratio zeta = c / (2 sqrt(k m)) = 0;
- reduced velocity Ur = U / (f_n D), with f_n = sqrt(k / m) / (2 pi) the
  natural frequency in vacuum.

Ur is varied by changing k at fixed U, D, nu and m, so Re stays at 100.
Lengths are in units of D, velocities in units of U and times in units of D/U.
Force coefficients are CD = F_x / (rho U^2 D / 2) and CL = F_y / (rho U^2 D / 2)
per unit span; the Strouhal number is St = f D / U.

## 2. CFD model

OpenFOAM 12 (openfoam.org), `foamRun -solver incompressibleFluid`, laminar,
PISO with two pressure correctors, second-order backward time stepping and a
fixed time step (0.01 D/U in production), linearUpwind convection, on the
medium mesh (23 632 cells; first cell 0.0075D at the wall, 160 cells around
the cylinder). The cylinder
moves with the `sixDoFRigidBodyMotion` motion solver, constrained to y
translation and fixed orientation, with a `linearSpring` restraint; the mesh
moves rigidly within 1D of the wall and is morphed out to 6D. Fluid forces and
body motion are coupled once per time step (loose coupling), which is stable at
m* = 10: added-mass instabilities of partitioned schemes appear at low mass
ratio.

Domain: 10D upstream, 25D downstream, +/-10D laterally (blockage 5 %).
Boundary conditions: uniform velocity at the inlet, p = 0 at the outlet, slip on
the lateral boundaries, no slip (moving wall) on the cylinder. The mesh is a
12-block structured O-grid; see `src/vdt/mesh.py` and
`cases/common/system/blockMeshDict`.

Each free-vibration run starts from the developed fixed-cylinder flow with the
cylinder at rest at y = 0 and runs in chunks of 30 D/U until the per-cycle
amplitude of y has settled (the last 11 cycle amplitudes vary by less than
max(1 %, 0.002D)) or 450 D/U have passed (flagged as not settled; this
happens below lock-in, where the response beats). It then records 43 cycles. Truth runs for the twin change
Ur during the recording by changing k at chunk boundaries.

## 3. Sampling in the cylinder-attached frame

Snapshots are taken every 0.3 D/U (about 20 per shedding cycle). At each
snapshot the solver writes U, p, vorticity and the cell centres, and the
fields are interpolated (linearly, on the Delaunay triangulation of the cell
centres) at the points of a 161 x 81 grid over [-2D, 14D] x [-4D, 4D] that
moves with the cylinder:

    q_body(x, y_b, t) = q(x, y_b + y_c(t), t).

Body-frame points within 0.6D of the centre are masked. Wake probe pressures
are read from the body-frame pressure field; surface pressures are those of
the wall-adjacent cells at 0, 90, 180 and 270 degrees from the front
stagnation point.

Why this frame: in the lab frame the cylinder moves through the grid, so the
field near the body changes discontinuously as grid points enter and leave the
solid. A linear basis (POD) or a convolutional filter then has to represent the
body translation itself, which needs many modes. In the body frame the body and
its boundary layer stay at fixed grid points; the translation appears only as
a smooth shift of the far field, and the wake is dominated by the shedding.
This is a sampling simplification: the body frame is non-inertial, and the
vorticity is that of the lab-frame velocity field, sampled at moving points.
Interpolation error is second order in the local cell size.

## 4. Reduced-order models

All models predict the masked vorticity field and y on the snapshot grid
(time step 0.3 D/U), conditioned on Ur. The state is x = [z, y], standardised
per component, where z is the latent vector.

- **POD.** The mean of the training snapshots is subtracted and the leading r
  modes that hold 99.9 % of the fluctuation energy are kept (thin SVD through
  the snapshot Gram matrix; r = 130). All POD coefficients share one scale in
  the standardised state, so a squared error in scaled units is proportional
  to the field L2 error.
- **CAE.** Four stride-2 3 x 3 convolutions (GELU) and a linear layer map the
  normalised field to z; the decoder mirrors them. Masked points are zero and
  excluded from the loss. The latent dimension d is chosen on the validation
  split from {8, 16, 32, 64} (d = 64).
- **DMD.** For each training Ur, an exact-DMD operator A with
  x_{k+1} = A x_k is fitted on the POD state; at test time the operator of the
  nearest training Ur is used.
- **LSTM dynamics.** A one-layer LSTM with 96 units takes [x_k, Ur] and its
  hidden and cell states (h_k, c_k); x_{k+1} = x_k + W h_{k+1} + b. POD-LSTM and
  CAE-LSTM share this model.

**Training.** Each training run is split by time: the first 80 % trains, the
last 20 % validates. No interpolation, extrapolation or truth run is used for
training or model selection. The LSTM is trained first with teacher forcing
(the true x_k is the input at every step), then with rollout training: after a
teacher-forced warm-up, the model is fed its own predictions for K steps and
the loss is taken on those steps; K grows from 1 to 40 over the phase. This
reduces exposure bias, the mismatch between training on true inputs and
running on predicted ones. The checkpoint with the lowest closed-loop
validation error is kept.

**Evaluation.** Every model is run closed-loop from the same 20-snapshot
warm-up at the start of each held-out run, to the end of the run (about 41
cycles). The field error is the relative L2 error over fluid points, averaged
over each cycle; y amplitude and frequency errors are taken over the first 10
cycles; phase drift is the Hilbert-phase difference of y.

## 5. Digital twin

The twin is a stochastic ensemble Kalman filter (EnKF, perturbed observations;
Evensen 2009) around the better DL-ROM, written in NumPy
(`src/vdt/twin/enkf.py`). Each of the N = 50 members carries its own full ROM
state: x, Ur, and the LSTM hidden and cell states (h, c).

**Forecast.** Each member advances one LSTM step with its own Ur. Ur follows a
random walk with a 1 % relative step per snapshot.

**Analysis.** The augmented state z = [x, Ur, h, c] is updated with the
ensemble Kalman gain K = P_zy (P_yy + R)^{-1}, where P_zy and P_yy are sample
covariances and R is the diagonal observation-noise covariance. Each member
assimilates a perturbed copy of the readings (Burgers et al. 1998). Spread is
kept by relaxation to prior spread (RTPS; Whitaker and Hamill 2012): after the
analysis, each component's spread is moved a fraction alpha of the way back to
its forecast spread. Multiplicative inflation of the forecast was tried first
and made the unobserved POD modes grow without bound (see DECISIONS).

**Hidden states.** The LSTM state (h, c) is the model's memory of the recent
trajectory. If the analysis moved x but left (h, c) untouched, the next
forecast would combine a corrected present with an uncorrected memory. Here
(h, c) are part of the analysed state, so they move with x through their
ensemble cross-covariance with the readings, exactly as unobserved parts of a
physical state would. The analysed h is clipped to [-1, 1], its range by
construction (h = o tanh(c)). The alternative (leave h and c as forecast) is
available as `hidden_update: frozen`.

**Sensors and observation operator.** Synthetic readings of y (noise 0.01D)
and of 1 to 4 wake pressure probes (noise 5 % of each probe's fluctuation RMS),
Gaussian and from fixed seeds. y is part of the state. Pressure is not, so a
ridge regression on x and quadratic terms of its leading principal components,
fitted on the training split, maps the state to the probe readings.

**Initial ensemble.** Ur is drawn from N(6.5, 1.5^2) (clipped to the training
range) and each member is warmed up on a random window of a random training
run: the twin knows neither the truth state, its phase, nor Ur.

**Inflation and calibration.** The RTPS factor is tuned on one training run
(Ur = 5.4), never on the truth runs: the value with the lowest field error
among those whose 90 % predictive interval of y covers 75 to 97 % of the
readings. Coverage is measured on the truth runs over 20
noise seeds: for y and the probes as the fraction of noisy readings inside the
one-step predictive interval, for Ur as the fraction of times the true Ur lies
inside the analysis interval.

## 6. Verification (E0)

- Fixed cylinder: St, mean CD and RMS CL compared with reference values.
- Mesh check: the production (medium) mesh against the next finer (fine) at
  dt = 0.01 D/U; time-step check: dt = 0.01 against 0.005 D/U on the
  production mesh. Both on the fixed cylinder and on the free cylinder at Ur = 5.4 (inside
  lock-in). Limits: St (or response frequency) below 1 %, mean CD below 2 %,
  A/D below 3 %.
- Free-vibration sanity across the training Ur: lock-in band with f/f_n near 1,
  peak A/D within the literature range.
- Moving-mesh quality: checkMesh at the time of largest displacement.

## 7. v2: phase-amplitude ROM

Lock-in VIV and the wake behind the cylinder are close to a limit cycle. The
v2 ROM gives the model that structure and lets the dependence on Ur live in a
few smooth functions instead of in network weights.

**Representation.** Every signal s (each POD coefficient of the field, y and
each wake probe) is a Fourier series in a phase phi,

    s(phi; Ur) = c_0(Ur) + sum_{h=1..6} m_h(Ur) sin(h phi + theta_h(Ur)),
    dphi/dt = 2 pi f(Ur).

The phase is referenced to the leading shedding POD mode (its fundamental is a
pure sine). For each training run the frequency f is the measured response
frequency and the coefficients are least-squares fits on its training split.

**Interpolation across Ur.** The frequency, the mean shifts c_0, the
magnitudes m_h and the angles theta_h (unwrapped across the runs in order of
Ur) are interpolated with Gaussian processes (Matern, nu = 1.5, with a small
fitted noise term; one GP per scalar for f and for y, one shared kernel for
the field and probe coefficients). Interpolating magnitude and angle instead of
the Cartesian coefficients keeps a phase that turns with Ur from looking like
an amplitude that vanishes. The GP standard deviation shows where the
interpolation is least reliable (figure 8).

**Frequency-scaled coordinate.** The vortex street is a travelling wave whose
wavelength scales with 1/f. Averaging the fields of two runs with different f
blurs the street instead of moving it. Before POD, each run is therefore
resampled onto xi = x0 + (x - x0) f / f_ref behind the cylinder (x0 = 0.5D,
f_ref the highest training frequency), and the predicted field is mapped back
with the interpolated f(Ur). With f_ref the highest frequency, xi <= x, so the
map and its inverse are exact for every training run inside the window.

**Closed-loop prediction.** From the common warm-up window, the initial phase
is the one that best fits the warm-up POD coefficients and y; the model then
runs with phi advancing at 2 pi f(Ur). It cannot drift in frequency beyond the
error of f(Ur), and it cannot represent beating or transients.

## 8. v2: filter

Both v2 twins use N = 100 members, relaxation to prior spread, and a random
walk on Ur, Ur <- Ur (1 + q eps), so that Ur can move after a change; q and the
RTPS factor are tuned on a stitched training scenario (training run at
Ur = 3.0 followed by the training run at Ur = 5.4).

**Phase-amplitude twin.** The state of a member is (phi, Ur, alpha), where
alpha scales the fluctuating part of every signal. Forecast: phi advances by
2 pi f(Ur) dt plus noise whose size follows the GP uncertainty of f; Ur takes
its random-walk step; alpha relaxes to one. The readings (y and the probes)
are the ROM signals at the member's state; the observation error adds the
training residual of the periodic fit to the sensor noise. In the analysis,
phi is an angle: its anomalies are taken about the circular mean and wrapped
to (-pi, pi] before the Kalman update, the result is wrapped back, and the
ensemble phase is summarised by its circular mean. The field estimate is the
ROM field at (circular-mean phi, mean Ur, mean alpha).

**POD-LSTM twin (v2 filter).** As in v1 (augmented hidden state), with
N = 100, RTPS and the tuned random walk on Ur.
