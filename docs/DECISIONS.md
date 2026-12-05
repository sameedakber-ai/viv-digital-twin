# Decisions and deviations

**Frozen targets:** the gate targets (`configs/default.yaml`, section `targets`), the E0
reference values and the metric definitions below were committed in `02bc503`
before any model was trained on CFD data. Later changes to them are listed here and
labelled.

Every default taken, every deviation from the original specification and every
downscaling step, in the order they were made. Numbers live in
`configs/default.yaml`; this file says why.

## Environment

- OpenFOAM 12 (openfoam.org), Ubuntu package `openfoam12` version 20250206,
  `linux64GccDPInt32Opt`. Python 3.11.15 via uv 0.12.3; torch 2.15.0 (CPU
  build). All versions are pinned in `uv.lock`.
- Hardware: Intel i7-6820HQ (2 physical cores, 4 threads), 16 GB RAM, WSL2. Up
  to 3 concurrent single-process OpenFOAM runs (`compute.n_workers`); 3 torch
  threads. The GPU (Quadro M2000M, compute capability 5.0) is not supported by
  current torch builds, so all training is on CPU and the networks are sized
  for it.
- Reused code: the typed YAML loader, content-addressed cache, parallel runner,
  plotting style and the template-rendered documentation check were copied
  from the author's earlier projects and adapted. There is no cross-repository
  dependency.

## CFD model

- Mesh: a 12-block structured O-grid (`src/vdt/mesh.py`), domain 10D upstream,
  25D downstream, +/-10D laterally (blockage D / 20D = 5 %), one cell deep
  (span 1 m). Three levels scale all cell counts by 0.7, 1.0 and 1.4 (coarse
  11 652, medium 23 632, fine 46 608 cells).
- Solver: `foamRun -solver incompressibleFluid`, laminar, PISO (one outer
  corrector, two pressure correctors), backward time scheme, linearUpwind
  convection, GAMG for pressure. Cost measurements on this machine: 0.032 s per
  step on the coarse mesh with a fixed cylinder and 0.066 s with mesh motion,
  so the full PIMPLE setting with two outer correctors (0.14 s per step on the
  medium mesh) was dropped.
- FSI coupling: `sixDoFRigidBodyMotion` with a `line` constraint along y, an
  `orientation` constraint, a `linearSpring` restraint (stiffness from Ur) and,
  for zeta > 0, a `linearDamper` (zeta = 0 here, so no damper). Every keyword
  was checked against the OpenFOAM 12 source
  (`src/rigidBodyMotion/sixDoFRigidBodyMotion`) and the `wingMotion2D_transient`
  tutorial. Coupling is loose (the body is moved once per time step with the
  forces of the previous step). With m* = 10 this is stable; no added-mass
  instability was seen. The Newmark integrator (beta = 1/4, gamma = 1/2) is used.
- `correctPhi` is off: there is no topology change, and switching it off saved
  about 30 % of the moving-mesh cost (the pcorr solve started from a unit
  residual every step).
- Mesh motion: rigid within 1D of the cylinder wall, morphed out to 6D, fixed
  beyond.
- Initial condition of free runs: the developed fixed-cylinder flow at t = 300
  D/U on the same mesh and time step (mapped with `mapFields -consistent`),
  with the cylinder at rest at y = 0. The specification says "start from rest";
  this is read as the structure starting from rest. It saves about 15 shedding
  cycles of start-up per run. The fixed cylinder starts shedding after a short
  transverse inlet pulse (v = 0.1 U for 5 <= t <= 10).
- Settling criterion: the spread (max - min) of the last 11 per-cycle
  amplitudes of y must be below max(1 % of their mean, 0.002 D). The absolute
  floor was added for responses so small (A/D near 0.01) that cycle-to-cycle
  noise exceeds 1 %. Runs that do not settle by t = 900 D/U are flagged and
  recorded anyway.
- Recording: 42 cycles at the response frequency measured over the settling
  window, plus one, sampled every 0.3 D/U (about 18 to 22 snapshots per cycle;
  20 for the fixed-cylinder period). The time step divides the sample interval
  so snapshots fall exactly on solver steps.
- OpenFOAM writes at absolute multiples of the write interval. Every solver
  call therefore uses a write interval that divides both its start and end
  times, so each call ends on a written time and the next call restarts from
  it. Restart files include the old-time fields (`U_0`, `Uf_0`, `Vc0`,
  `meshPhi`) and the rigid-body state, so restarts keep second-order time
  stepping.

## Mesh and time step (E0 outcome so far)

- Exploratory runs on the coarse mesh at dt = 0.02 D/U: the maximum Courant
  number rises with the response amplitude, from 0.8 at rest to 1.7 at
  A/D = 0.6, because the near-wall cells see the body velocity.
- Mesh check on the fixed cylinder at dt = 0.01 D/U: coarse St = 0.1660,
  medium St = 0.1681, a 1.25 % change, above the 1 % limit (mean CD changed by
  0.6 %). The coarse mesh is therefore not admissible and downscaling step 1
  (coarsen the mesh) cannot be applied. Production moved to the medium mesh;
  the mesh check is now medium against fine (46 608 cells).
- Time step on the medium mesh, fixed cylinder: dt = 0.02 against 0.01 changed
  St by 0.36 % and mean CD by 0.5 % (within limits). Free cylinder at
  Ur = 5.4: with dt = 0.01 the response settled at A/D = 0.595; with dt = 0.02
  it hovered near 0.48 with visible cycle-to-cycle variation, a change of about
  19 %. The maximum Courant number at that amplitude is about 2.4 with
  dt = 0.02. Production therefore uses dt = 0.01 D/U, and the time-step check
  compares 0.01 with 0.005. A training run already started at dt = 0.02 was
  discarded. The level names (`base` 0.02, `half` 0.01, `quarter` 0.005) were
  kept so that finished runs keep their cache keys.
- Free-vibration time-step check at the production setting (Ur = 5.4):
  dt = 0.005 settled at A/D = 0.567 against 0.595 with dt = 0.01, a 4.7 %
  change, above the 3 % limit. The coupling is loose (the body moves with the
  forces of the previous step), which adds an error of first order in dt to
  the energy transfer; the sequence over dt (0.48 unsteady at 0.02, 0.595 at
  0.01, 0.567 at 0.005) is not monotone, so no extrapolation is attempted.
  Making the coupling implicit (PIMPLE outer correctors with mesh motion in
  each) would cost 2 to 3 times more per step and require repeating every run,
  which the compute budget does not allow. This criterion is reported as
  failed. The forced-oscillation fallback of the specification was not taken:
  the coupling is stable, the other checks pass, and the fallback would remove
  the two-way coupling the project is about. The twin results are internally
  consistent (truth and training data come from the same solver setting), but
  absolute amplitudes carry an uncertainty of about 5 % from the time step.
- The fine-mesh check run at dt = 0.01 shows cycle-to-cycle amplitude
  variation of a few per cent (Courant number near 1.7 at peak displacement on
  that mesh) and did not meet the 1 % settling test. The E0 check runs are
  therefore capped at 300 D/U of settling (`verification.check_max_settle_time`)
  and then record 12 cycles; the mesh comparison uses the mean amplitude of
  those cycles and the run is flagged as not settled.
- Below lock-in the response beats: at Ur = 4.4 the cycle amplitude wanders
  between 0.07 and 0.14 after 200 D/U, so the 1 % settling test may never be
  met, and the 900 D/U cap would add about 10 hours over the runs at low and
  high Ur. Campaign runs are therefore capped at 450 D/U of settling (about 75
  shedding cycles; `cases.max_settle_time`) and flagged as not settled if they
  reach it. Runs already finished or running had settled before 450 D/U, so
  their outputs are unchanged; their cache entries were renamed to the new keys
  (`scripts/migrate_keys.py`).
- Cost consequence: one free-vibration run on the medium mesh at dt = 0.01
  takes about 85 minutes of wall time with three runs sharing two physical
  cores, above the 45-minute target. Downscaling step 1 is excluded by the
  mesh check, step 2 would invalidate the cache (below), so step 3 is applied:
  8 training values of Ur instead of 12 (3.0, 4.4, 4.8, 5.1, 5.4, 6.0, 7.3,
  10.0; dropped 3.8, 5.7, 6.5, 8.4). The truth runs were shortened before they
  were run: T1 45 cycles (60 planned), T2 12 + 30 cycles (15 + 45), T3 8 + 30
  + 8 cycles (10 + 40 + 10).
- The free-vibration check runs record 12 settled cycles
  instead of 42: enough for A/D, f and mean CD, at a fraction of the cost.
- Downscaling step 2 (record 40 instead of 42 cycles) was not applied: the
  protocol section is part of every cache key, so the change would have
  discarded the finished fixed-cylinder runs for a 5 % saving.
- Exploratory runs on blockage (lateral boundaries at +/-20D) were started and
  stopped unfinished when production moved to the medium mesh; the domain stays
  at +/-10D as specified. Placzek et al. (2009) used the same blockage.

## Reference values for E0

- Fixed cylinder: the midpoints of the spread of well-established unconfined
  studies in Qu et al. (2013), Table 1: St = 0.165 (0.164 to 0.166),
  CD = 1.327 (1.318 to 1.336), RMS CL = 0.2285 (0.222 to 0.235). Tolerances:
  3 % on St and 5 % on CD (the specification's defaults) and 5 % on RMS CL (no
  default given; the CD value taken). The best-resolved single case of Qu et
  al. (H = 120D) is St = 0.1648, CD = 1.319, RMS CL = 0.225; Williamson's
  (1988) fit gives St = 0.1643. No blockage correction is applied; at 5 %
  blockage CD and RMS CL are expected to be somewhat higher than unconfined
  values (Qu et al. 2013, Table 2; Placzek et al. 2009).
- Peak A/D: 0.49 to 0.60 in 2D studies near Re = 100 with m* from about 3 to
  10 and zeta near 0 (Menon and Mittal 2021: about 0.49 at U* = 6, Re = 100,
  m* about 6.4 in the pi D^2/4 convention; Placzek et al. 2009: 0.58, Re = 100,
  m* = 3.3; Singh and Mittal 2005: about 0.6, Re = 100, m* = 10, two degrees of
  freedom; Leontini et al. 2006: about 0.6 at Re = 200, m* = 10). No source
  matches Re = 100, m* = 10, zeta = 0, transverse only and states the peak in
  its text, so the range is widened by +/-10 %: [0.44, 0.66].
- Timing, stated plainly: these reference values were fixed after the first
  coarse-mesh results were visible (fixed cylinder St 0.1655, CD 1.385, RMS CL
  0.248; one free run at Ur = 5.1 with A/D 0.678). The placeholder values in
  the first configuration (St 0.164, CD 1.35, RMS CL 0.23, A/D 0.5 to 0.65)
  were guesses written before any reference had been checked; the values above
  come from the cited papers, not from the results.

## Sampling in the cylinder-attached frame

- At every sample time during recording the solver writes U, p, vorticity and
  the cell centres. Python interpolates them (linear, on the Delaunay
  triangulation of the cell centres) directly at the body-frame grid points,
  which lie in the lab frame at (x, y_b + y(t)): 161 x 81 points over
  [-2D, 14D] x [-4D, 4D] (spacing 0.1D). Body-frame points with r < 0.6D are
  masked. Why the body frame: it keeps the cylinder at a fixed grid location,
  so POD modes and convolution filters do not have to represent the
  translation of the body; the cost is that the far field appears to move with
  -y(t), which is smooth and low-rank.
- The first implementation sampled with an OpenFOAM `sets` function object on
  a lab-frame grid with a 1D margin, then shifted each column by -y(t). On a
  moving mesh that function object rebuilds its search tree and re-locates
  every sample point after each mesh motion, i.e. every time step: recording
  ran about 5 times slower than settling (5.6 s per snapshot). The two training
  runs that had started recording that way were discarded. (OpenFOAM's
  `boxUniform` set also fails with one point in z, so that version used an
  explicit `points` set.) Python sampling costs about 0.12 s per snapshot.
- Wake probes are read from the body-frame pressure field by bilinear
  interpolation (8 candidate locations). Surface probes (4, at 0, 90, 180 and
  270 degrees from the front stagnation point, 0.0025D outside the wall) are
  the pressure of the cell nearest each body-frame probe point, i.e. a
  wall-adjacent cell. They were first recorded with an OpenFOAM `probes`
  function object (`fixedLocations false`), but OpenFOAM re-locates such probes
  in lab coordinates at every restart, so with the cylinder displaced a probe
  could fall inside the body (the 270-degree probe returned -inf in the E0
  check run). They are now taken in Python from the same written cell data as
  the fields. The OpenFOAM probe output is still written but not used. The E0
  free-vibration check runs, which do not use surface pressure, keep the old
  values.
- Stored per run: y, CL, CD at every solver step; vorticity, u and v on the
  body-frame grid at every snapshot (float32), and the 8 wake and 4 surface
  probe pressures. The pressure field itself is not stored.

## Twin truth runs

- Deviation: T2 and T3 change Ur through the spring stiffness, not through a
  time-varying inlet velocity. At fixed fluid and structure, a change in U
  changes Re and Ur together (Re = UD/nu, Ur = U/(f_n D)). The ROMs are trained
  at Re = 100 and conditioned on Ur only, so an inlet-speed change would add an
  unmodelled Re change and the twin's Ur estimate would no longer have a true
  value. Changing the stiffness changes Ur at fixed Re; in dimensionless terms
  it is a change in flow speed with the viscosity scaled to hold Re. The
  `viv_varying_inlet` template of the specification is therefore not used.
- The step of T2 is realised over one sample interval (0.3 D/U). The ramp of T3
  is a staircase with a stiffness update every 1.5 D/U (5 snapshots).
- Cycle counts of T1 to T3 are converted to time with the nominal
  fixed-cylinder period 1/St_ref.
- T1 (Ur = 5.55) is also the interpolation test case at that Ur (one run,
  60 cycles). Both uses are held out from training and tuning.

## Reduced-order models

- Field: vorticity. It is a single scalar, it is zero in the free stream so the
  far field carries no energy, and it shows the vortex street directly. The
  cost is that thin shear layers need more POD modes than u and v would.
- POD energy, changed after the freeze and before any training (a
  hyperparameter, not a target): with the first three training runs, keeping
  99 % of the fluctuation energy (r = 29) left a mean projection error of 8.7 %
  on the validation split (the end of each training run), close to the 10 %
  gate at 5 cycles, so the gate would have measured truncation rather than
  dynamics. 99.9 % (r = 45 on those runs) leaves 2.8 %. The specification
  asks for 99 % or more; 99.9 % is used. No test or truth run was used.
- First full training (all eight training runs; validation data only):
  r = 130 POD modes for 99.9 % energy. The POD-LSTM did not learn (validation
  rollout error 0.81 in scaled units, against 0.0013 for the CAE-LSTM)
  because each POD coefficient had been standardised to unit variance, so the
  130 modes, most of them tiny, weighed equally in the loss. Fix: one common
  scale for all POD coefficients (`rom.pod_common_scale`), so a squared error
  in scaled units is proportional to the field L2 error. The CAE validation
  reconstruction error was 15.6 %, 12.0 % and 10.5 % for latent sizes 8, 16
  and 32 and still falling, so no CAE-LSTM could meet the 10 % gate. Changes:
  latent 64 added to the candidates, 60 epochs instead of 30, every second
  training snapshot instead of every third (each candidate trained in about
  3.5 minutes, well inside the budget). Both are hyperparameter changes made
  on validation data after the freeze; no test or truth run was used. The
  first models are kept outside the repository.
- DMD: one exact-DMD operator per training run on the scaled POD state
  (coefficients and y), the nearest training Ur at test time. No operator
  interpolation.
- LSTM dynamics (both DL-ROMs): residual map x_{k+1} = x_k + W h_{k+1} on the
  standardised state, Ur as an extra input. Training: teacher forcing, then
  rollout training with a horizon growing from 1 to 40 steps (a curriculum);
  Gaussian input noise (0.02 in scaled units) during teacher-forced steps; the
  checkpoint with the lowest validation rollout error (rollout phase only) is
  kept. Validation is the last 20 % of each training run by time.
- CAE: four stride-2 convolutions to a linear latent layer and the mirror
  decoder. Latent dimension chosen from {8, 16, 32} as the smallest whose
  validation reconstruction error is within 5 % of the best. CPU budget: the
  autoencoder sees every third training snapshot (about 7 per cycle) for 30
  epochs; a CPU benchmark gave about 1.3 s per batch of 32 while the CFD
  campaign was running.

## Metrics (fixed before training)

- Field error e(t) = ||w_pred - w||_2 / ||w||_2 over fluid points (full-field
  norm); the fluctuation-normalised error (denominator ||w - mean_t(w)||) is
  reported alongside. Error at horizon h cycles is the mean of e over the cycle
  (h - 1, h]; the cycle length is the run's measured response period.
- Rollouts start after a 20-snapshot warm-up (about one cycle) taken from the
  test run and encoded by each model's own encoder; every model uses the same
  window. One rollout per test run, to the end of the run (41 cycles).
- y amplitude and frequency errors: mean per-cycle amplitude and mean-crossing
  frequency over the first 10 rollout cycles, relative to the CFD values.
- The "better DL-ROM" (for the E1 gates and for the twin) is the one with the
  lower median interpolation field error at 5 cycles.

## Twin

- Augmented state: scaled ROM state (latent and y), Ur and the LSTM hidden and
  cell states (`hidden_update: augmented`). The analysis updates (h, c)
  through their ensemble cross-covariance with the observations.
- Probe observation operator: ridge regression on the scaled state plus the
  pairwise products of its 12 leading principal components, fitted on the
  training split, ridge weight chosen on the validation split.
- Noise: sigma_y = 0.01 D; sigma_p = 5 % of the RMS of each probe's
  fluctuation about its mean (the mean pressure depends on the arbitrary
  reference p = 0 at the outlet, so the fluctuation RMS is the meaningful
  scale). Noise is drawn from fixed seeds.
- Initial ensemble: Ur ~ N(6.5, 1.5^2) clipped to the training range [3, 10];
  each member is warmed up on a random window of a random training run, so the
  twin starts with no knowledge of the truth state, phase or Ur. Ur follows a
  random walk with 1 % relative step per snapshot and is clipped to the
  training range after each analysis.
- Open-loop baseline: the same ROM warmed up on the first 20 truth snapshots
  and given the true initial Ur (an optimistic baseline: it knows the state,
  the phase and Ur at the start).
- Inflation: chosen on the training run at Ur = 5.4 (5 seeds) from
  {1.0, 1.02, 1.05, 1.1, 1.2, 1.3} as the value with the lowest field error
  among those whose y coverage lies in [75 %, 97 %], else the value with
  coverage closest to 90 %. Never tuned on truth runs.
- Coverage: y and probes use the one-step predictive interval (forecast
  ensemble plus observation noise) against the noisy readings; Ur uses the
  analysis ensemble against the true Ur. The first 5 cycles are excluded
  (spin-up). Coverage is pooled over 20 noise seeds.
- T1 gates use the window [10, 11) cycles after the twin starts. The Ur
  interval check uses the step nearest to 10 cycles.
- T2 lag: the time after the step from which the ensemble-mean Ur stays within
  5 % of the new value to the end of the run, in cycles of the post-step
  response period.
- Virtual sensing: probes only (no displacement), k in {1, 2, 4, 8}, the first
  k of the order [2, 3, 0, 1, 4, 5, 6, 7]; field error averaged after 10 cycles.

## Interruptions

- The host slept several times and rebooted twice during the campaign. Runs
  resume from their last written time. After the first reboot some
  last-written times had empty files and output logs ended in NUL bytes; the
  output parsers now skip such lines and `scripts/recover_cases.py` deletes
  incomplete time directories. After the second reboot the only restart point
  of T3 (t = 531.3 D/U, during the ramp) was incomplete, so T3 was rerun from
  the start. The solver driver now calls `sync` after every solver call.
- Solver times reported for the runs are the execution times in the solver
  logs (`scripts/refresh_wall_times.py`), not wall-clock times, which include
  the sleep periods.

## Twin changes after the first E2 attempt

- The first E2 run produced overflow during inflation tuning on the training
  run. Diagnosis on the training run only (Ur = 5.4; no truth run used): with
  the ensemble started from the true state, assimilation kept the field error
  between 4 % and 25 % over the run, against 100 % for the same ensemble
  without data, while large inflation could push the LSTM hidden state out of
  its range and blow up the forecast. Changes: the analysed hidden state h is
  clipped to [-1, 1], its range by construction (h = o tanh(c)); a diverged
  tuning run counts as infinite error. Everything else in the twin is as
  frozen. Tried and not adopted (no gain on the training run): leaving h and c
  untouched by the analysis (`hidden_update: frozen`).

## Evaluation order

- The final ROM weights were committed in `2a0d680` before any test or truth run
  was evaluated. While the last test runs were still computing, the evaluation
  code was run once on the three finished interpolation runs (Ur = 4.6, 5.55,
  6.25) to check it for bugs. It showed large rollout errors (for example
  POD-LSTM at Ur = 5.55: 18 % at 1 cycle, 48 % at 5 cycles, amplitude error
  40 %). A check on the validation split of the training runs (same Ur as in
  training, held-out time) gave 5 to 9 % at 5 cycles with amplitude and
  frequency errors below 1 % (except the beating run at Ur = 4.4), so the
  evaluation is not at fault: the models do not interpolate between the eight
  training values of Ur. The primary E1 and E2 results use these frozen
  models unchanged. Anything tried afterwards to improve generalisation in Ur
  is labelled post hoc.

## Process

- Before the freeze the whole pipeline was built and debugged on the analytic
  toy backend. One check with a better-trained toy ROM (not part of the
  results) confirmed that the twin can estimate Ur on the toy: Ur 5.246 against
  5.25, y coverage 0.87 at 90 % nominal.
- Campaign runs started while E0 was still running. The first ones (coarse
  mesh, then dt = 0.02 on the medium mesh) were discarded when E0 ruled those
  settings out; every reported run uses the final production setting. E0 did
  not pass in full (RMS CL and the free-vibration amplitude checks failed, see
  the E0 sections above); the campaign was continued on the production setting
  and the failures are reported.

## Data and scope

- Sampled CFD arrays (`data/cfd/*.npz`, one per run, 2.0 GB in total)
  are too large for the repository and are published as assets of the GitHub
  release `data-v1`; `make data` downloads them. The run summaries
  (`data/cfd/*.json`), the trained weights (`data/models/`, 15 MB) and all
  results are in the repository.
- v2: the four extra training runs and the post hoc tight-coupling run were
  added to the same release (30 arrays, 2.4 GB in total). The v2 weights are
  in the repository: `data/models/` (62 MB, now including the 8-value
  phase-amplitude ROM) and `data/models-12ur/` (69 MB, the 12-value data
  ablation).
- The stretch goals (neural ODE or Koopman latent model; two degrees of
  freedom) were not attempted: the main gates did not pass, and the compute
  budget was spent.
- Fresh-clone check (temporary directory, no OpenFOAM run, no CFD arrays):
  `make test` passed (45 tests, under two minutes) and `make report`
  reproduced every figure and both generated documents byte for byte.

# v2 pass

v1 is tagged `v1`; its summary and E1/E2 results are kept unchanged in
`results/v1/`. The v2 gates are the v1 gates, unchanged (`configs/default.yaml`,
section `targets`); no threshold is loosened.

## v2 plan (frozen before any v2 evaluation on test or truth runs)

1. **Extra CFD (bounded).** Up to four training runs that fill the largest
   gaps between the v1 training values, inside the lock-in band and at its
   edges, avoiding every test and truth value: Ur = 8.65 (gap 7.3 to 10.0,
   upper edge), 4.2 (gap 3.0 to 4.4, lower edge), 6.65 (gap 6.0 to 7.3) and 5.7
   (gap 5.4 to 6.0), in that order. Budget: 12 hours of wall time; median
   solver time of a v1 free-vibration run is 1.9 h. Two runs at a time, so one
   core stays free for the ROM and filter work. These runs are used only for
   the data ablation (item 5).
2. **Phase-amplitude ROM (no new CFD).** Field = mean + POD modes; each POD
   coefficient and y are Fourier series in a phase phi with dphi/dt = 2 pi f(Ur)
   (phase referenced to y). The harmonic coefficients, the frequency and the
   mean shifts are fitted per training run and interpolated across Ur with
   Gaussian processes, which also give an uncertainty between training points.
   DMD, POD-LSTM and CAE-LSTM (v1 weights) are the baselines on the same
   closed-loop protocol.
3. **New metrics (reported alongside, replacing nothing).** Phase error, y
   amplitude error, and a phase-aligned field error: per evaluation cycle, the
   prediction is shifted by the lag (within half a cycle) that minimises its
   error, and that error is reported next to the raw field error.
4. **Filter fixes.** Ur as a slowly varying state with random-walk process
   noise; RTPS inflation; N = 100 by default (study 20, 50, 100, 200); for the
   phase-amplitude twin, the phase is updated as an angle (anomalies wrapped,
   circular mean). The Ur process noise and the RTPS factor are tuned on
   training runs only, using a stitched step scenario (training run at
   Ur = 3.0 followed by the training run at Ur = 5.4). Both twins (POD-LSTM and
   phase-amplitude) are evaluated on T1 to T3, virtual sensing (1, 2, 4, 8
   probes), coverage over 20 seeds and speed.
5. **Data ablation.** After the extra runs, the best ROM (and POD-LSTM, to
   complete the two-by-two table) is retrained on 12 training values and the
   test and truth runs are evaluated once more.

The plan above was committed in `d92de99`, before any v2 evaluation.

Tuning uses training runs only. T1 to T3 and the test runs are evaluated once
per frozen configuration; anything else is labelled post hoc.

## v2: phase-amplitude ROM configuration (training runs only)

Chosen by leave-one-run-out on the six interior training runs (fit on the
other seven, roll out on the held-out end of the left-out run), before any
test or truth run was evaluated:

- Harmonics: with the exact per-run coefficients, the error floor on the
  held-out time is 14 to 16 % with H = 4 and 5 to 7 % with H = 6 inside
  lock-in; H = 6 is used (H = 8 gave the same leave-one-out error).
- Cartesian interpolation of the Fourier coefficients failed (leave-one-out
  median 74 to 83 %): with the phase referenced to y, the coefficients rotate
  with Ur. Each harmonic is therefore interpolated as a magnitude and an
  unwrapped angle; the phase is referenced to the leading shedding mode
  (median 82 % against 82 % for the y reference, not decisive; wake kept);
  Matern (nu = 1.5) beat RBF (74 % against 83 %).
- With the exact phase given, the interpolated field shapes still had 50 to
  87 % error at a left-out Ur, while the frequency was within 0.5 %: averaging
  vortex streets of different wavelength blurs them. The streamwise coordinate
  behind the cylinder is therefore scaled by the response frequency,
  xi = x0 + (x - x0) f / f_ref with f_ref the highest training frequency (so
  the map and its inverse are exact for every training run). Leave-one-out
  median at 5 cycles: 67 % scaled against 81 % unscaled (phase-aligned 62 %
  against 79 %). Scaled is used. A first version with f_ref the lowest
  frequency lost the far wake of high-frequency runs (21 to 28 % error even at
  the training Ur) and was discarded.
- At the training Ur (held-out time) the chosen model has 3 to 8 % field error,
  flat over the horizon, except the beating run at Ur = 4.4 (60 %), which a
  periodic model cannot represent.
- Leave-one-out doubles the gap between training points, so it is pessimistic
  for the test cases, which sit between neighbouring training values.

## v2: filter configuration (training runs only)

- Both twins use N = 100 (study 20, 50, 100, 200), RTPS, and a random walk on
  Ur. The Ur step (relative, per snapshot; grid 0.005, 0.01, 0.02, 0.04) and
  the RTPS factor (0.25, 0.5, 0.75, 0.9) are tuned per twin on a stitched
  training scenario: the training run at Ur = 3.0 followed by the one at 5.4,
  3 seeds per setting. Rule: lowest mean relative Ur error after the stitch
  among settings with y coverage in [75 %, 97 %]; if none, the lowest sum of
  that error and the distance of the coverage from 90 %.
- Phase-amplitude twin: state (phase, Ur, amplitude factor); phase noise from
  the GP frequency uncertainty plus a floor of 0.02 rad per snapshot;
  amplitude factor relaxes to 1 (0.99 per snapshot, noise 0.01); observation
  error = sensor noise plus the mean training residual of the periodic fit.
- A probe on the stitched scenario (before tuning) showed that Ur is not
  identifiable outside lock-in: with the cylinder nearly still, the readings at
  Ur = 3.0 and 10 look alike, and the estimate went to the upper bound before
  the stitch and to the true value within a cycle after it.
- POD-LSTM twin: as v1 (augmented hidden state, h clipped), with N = 100 and
  the tuned Ur step and RTPS.

## v2: evaluation record

- E1 v2 and E2 v2 with the eight v1 training values were each run once, after
  the configuration commits above (`1e3bd76` for the ROM, `27adb86` for the
  filter). The v1 models (DMD, POD-LSTM, CAE-LSTM) are the v1 weights; their
  new phase-aligned errors on the test runs are a re-analysis of the same
  rollouts.
- Extra CFD: Ur = 8.65, 4.2, 6.65 and 5.7 ran two at a time from 16:54 to
  21:17 (4.4 h of wall time, 8.2 h of solver time; median per run 2.1 h).
  Ur = 4.2 (beating) and 8.65 (outside lock-in) reached the settling cap and
  are flagged as not settled. All four fitted the 12-hour budget.
- Data ablation: the POD-LSTM (and DMD) and the phase-amplitude ROM were
  refitted on the twelve training values (weights in `data/models-12ur/`; the
  CAE was not retrained, it is not part of the ablation table) and the test
  and truth runs were evaluated once more with the same, already frozen,
  filter settings and tuning rule.
- Post hoc (optional item 5): one free-vibration run at Ur = 5.4 with three
  outer PIMPLE correctors, the mesh and body moved in each
  (`scripts/tight_coupling.py`). It started in parallel with the extra runs,
  slowed them, and was paused until they had finished.

## v2: results that changed the documents

- The headline figure is now the v2 T2 result with twelve training values,
  because that configuration meets the re-convergence gate (median 8.7
  cycles). The v1 figure is kept below it, and the eight-value v2 figure next
  to it.
- Post hoc coupling check (Ur = 5.4, dt = 0.01, three outer correctors):
  A/D = 0.540 against 0.595 with the loose coupling; the two loose runs
  (dt = 0.01 and 0.005) extrapolate linearly to 0.538 at dt -> 0. The E0
  amplitude sensitivity is the first-order error of the loose coupling. The
  campaign was not rerun; the limitation is stated in the README. Solver time
  2.5 h (three outer iterations per step).
- CFD used by v2: four extra training runs (8.2 h of solver time, 4.4 h of
  wall time) and the post hoc coupling run (2.5 h of solver time).
