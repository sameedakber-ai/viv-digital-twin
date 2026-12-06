# Walkthrough

A guided path through the code, in the order the data flows. Each step names
the file, what it does and what to check when reading it. Sections 1 to 7
follow the v1 pipeline; section 8 lists what v2 added on top of it (the v1
code is unchanged and still runs).

## 1. Configuration and dimensionless groups

- `configs/default.yaml`: every number. The `targets` section holds the gates,
  frozen before training (see `docs/DECISIONS.md`).
- `src/vdt/config.py`: strict typed loader; an unknown or missing key is an
  error.
- `src/vdt/nondim.py`: Ur, m* and zeta to spring stiffness, mass and damping
  and back. With U = D = rho = 1 and a span of 1 m, m = 10 pi / 4 and
  k = m (2 pi / Ur)^2.

## 2. One CFD run

- `src/vdt/mesh.py`: the O-grid geometry and grading for `blockMeshDict`.
- `cases/common`, `cases/fixed_cylinder`, `cases/viv_template`: Jinja2
  templates of the OpenFOAM case. The FSI part is
  `cases/viv_template/constant/dynamicMeshDict`: `sixDoFRigidBodyMotion`, a
  `line` constraint along y, a `linearSpring`.
- `src/vdt/simulators/openfoam.py`: the run protocol.
  1. `_run_fixed`: the fixed cylinder for 300 D/U; its developed flow is the
     initial condition of every free run on that mesh.
  2. `_run_free`: map that flow, release the cylinder at y = 0, run in chunks
     until the cycle amplitudes settle (`postprocess.is_settled`), then record.
  3. `record_segments`: splits the recording into solver calls; a T2 or T3
     schedule changes the stiffness between calls.
  4. `_collect_snapshots`: reads the written cell data and samples it in the
     body frame (`sampling.sample_body_frame`).
- `src/vdt/cache.py` and `src/vdt/runner.py`: content-addressed cache (the key
  hashes the case templates, the configuration subset and the run spec) and
  the parallel, resumable runner.

## 3. Post-processing

- `src/vdt/postprocess.py`: cycles between mean crossings, per-cycle
  amplitude, settling, St, CD, CL, f/f_n, Hilbert phase.
- `src/vdt/experiments/e0_verify.py`: the E0 benchmark, mesh and time-step
  checks and the lock-in sanity checks.

## 4. Reduced-order models

- `src/vdt/rom/data.py`: a run on the snapshot grid; the split by time.
- `src/vdt/rom/pod_lstm.py`: POD and the `LatentROM` wrapper (encoder +
  scaler + dynamics).
- `src/vdt/rom/training.py`: the LSTM map and its two training phases.
  Read `train_lstm`: the switch from teacher forcing to rollout training is
  the exposure-bias treatment.
- `src/vdt/rom/cae_lstm.py`: the autoencoder and the latent-size rule.
- `src/vdt/rom/dmd.py`: the linear baseline.
- `src/vdt/rom/rollout.py` and `src/vdt/experiments/e1_rom.py`: closed-loop
  rollouts from one shared warm-up window and the metrics.

## 5. The twin

- `src/vdt/twin/enkf.py`: the stochastic EnKF analysis in about 15 lines,
  plus the exact Kalman filter used by the tests.
- `src/vdt/twin/sensors.py`: noise model and the learned probe operator.
- `src/vdt/twin/scenarios.py`: `run_twin`, one forecast-inflate-analyse cycle
  per snapshot. The augmented state stacks [x, Ur, h, c]; read how h and c
  are unpacked after the analysis.
- `src/vdt/twin/metrics.py` and `src/vdt/experiments/e2_twin.py`: coverage,
  re-convergence lag, inflation tuning on a training run, the truth-run
  experiments.

## 6. Tests

- `tests/test_enkf.py`: the EnKF matches the Kalman filter on a
  linear-Gaussian problem and recovers an unknown parameter.
- `tests/test_sampling.py`: moving-frame sampling on analytic fields.
- `tests/test_rom.py`: each DL-ROM overfits a small oscillator.
- `tests/test_integration.py`: the whole pipeline on the analytic toy backend
  (`src/vdt/simulators/analytic.py`, a wake-oscillator model) in under three
  minutes.
- `tests/test_rom.py` (v2): the phase-aligned error removes a pure phase
  shift; the phase-amplitude ROM fits and interpolates a family of
  oscillators.
- `tests/test_pa_twin.py`: angle wrapping, circular mean, and the stitched
  tuning scenario keeping one time axis.
- `tests/test_integration_v2.py`: E1 v2 and E2 v2 end to end on the analytic
  backend.

## 7. Reports

- `src/vdt/experiments/report.py`: `results/summary.json`, the figures, and
  README and RESULTS_SUMMARY rendered from `docs/templates/` so that every
  quoted number comes from the results; `make check-docs` verifies it.
- `results/v1/`: copies of the v1 results as they were at the `v1` tag; v2
  never overwrites them. `report.py` reads them for the v1 column of the gate table.

## 8. v2

The plan, the frozen configurations and the evaluation record are in
`docs/DECISIONS.md` (sections starting "v2"); the method is in
`docs/METHODS.md`, sections 7 and 8.

**Configuration.** `configs/default.yaml` gains `cases.train_ur_extra` (the
four extra training values), `rom_v2` (harmonics, GP kernel, phase reference,
the Ur grid) and `twin_v2` (ensemble size and the sizes of the ensemble study,
the tuning grids for the Ur random walk and RTPS, the stitched tuning runs).
`src/vdt/config.py` checks that no extra value coincides with a training,
test or truth value.

**Extra CFD.** `src/vdt/experiments/common.py`: `campaign_specs` has an
`extra` group; `scripts/run_specs_subset.py` runs those runs alone through
the same cached runner.

**Phase-amplitude ROM.** `src/vdt/rom/phase_amp.py`, read in this order:
1. `remap_x`: the frequency-scaled streamwise coordinate.
2. `fit_run`: the Fourier fit in phase of one training run, with the phase
   referenced to the leading shedding mode.
3. `to_polar` / `from_polar` and `PhaseAmpROM.fit`: the GPs across Ur on
   magnitude and unwrapped angle, tabulated on the Ur grid.
4. `PhaseAmpROM.signals` and `fields`: the model at a given (phase, Ur,
   amplitude factor); `initial_phase` and `rollout_fields`: the closed-loop
   prediction from the warm-up window.
5. `reliability`: the GP mean and standard deviation of f and A/D (figure 8).

**Metrics.** `src/vdt/rom/rollout.py`: `aligned_errors`, the phase-aligned
field error reported next to the raw error.

**E1 v2.** `src/vdt/experiments/e1_v2.py`: builds the phase-amplitude ROM on
the training runs and evaluates it, DMD, POD-LSTM and CAE-LSTM with the same
warm-up and metrics; writes `results/v2/e1_<tag>.json`.

**Twin.** `src/vdt/twin/enkf.py`: `rtps`, relaxation to prior spread.
`src/vdt/twin/pa_twin.py`: `run_pa_twin`; check how the phase anomalies are
wrapped about the circular mean before `analysis` and wrapped back after it.
`stitch` builds the tuning scenario from two training runs.
`src/vdt/experiments/e2_v2.py`: `Twins` holds both twins (POD-LSTM with the
v2 filter, and phase-amplitude); `tune` selects the random-walk step and the
RTPS factor on the stitched scenario only; `run` evaluates T1 to T3, coverage
over the noise seeds, virtual sensing, the ensemble-size study and the speed,
and writes `results/v2/e2_<tag>.json` and `e2_<tag>_series.npz`.

**Data ablation.** `scripts/run_v2.py e1|e2 [--extra]`: with `--extra` the
training set is the 8 v1 values plus the 4 extra ones and the models go to
`data/models-12ur/`, so `data/models/` keeps the v1 and 8-value weights.
`make v2` runs all four steps.

**Post hoc coupling check.** `scripts/tight_coupling.py`: one run at Ur = 5.4
with the fluid and the body converged within each time step; its summary is
`data/cfd/6aa991d96b0fc43a.json`.

**Report.** `src/vdt/experiments/report.py`: `build_v2` assembles the v1 to
v2 gate table, the ablation and the coupling check into `summary.json` under
`v2`; `src/vdt/plotting.py`: `fig_v2_rom` (figure 8) and the T2 figures 9
and 10.
