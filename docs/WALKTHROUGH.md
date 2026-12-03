# Walkthrough

A guided path through the code, in the order the data flows. Each step names
the file, what it does and what to check when reading it.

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

## 7. Reports

- `src/vdt/experiments/report.py`: `results/summary.json`, the figures, and
  README and RESULTS_SUMMARY rendered from `docs/templates/` so that every
  quoted number comes from the results; `make check-docs` verifies it.
