# A digital twin of vortex-induced vibration

A 2D CFD model of an elastically mounted cylinder (OpenFOAM, two-way fluid-structure coupling) generates training data for deep-learning reduced-order models (POD-LSTM, CAE-LSTM) and a linear DMD baseline, and an ensemble Kalman filter wraps the better model into a digital twin that assimilates sparse noisy sensors and estimates the reduced velocity. Most of the frozen targets are not met: the models do not interpolate between their training values of the reduced velocity, so the twin recovers a constant reduced velocity but does not track a changing one; every result and failure is reported below.

<!-- Generated from docs/templates/README.md.j2 by `make report`; edit the template, not this file. -->

## v1 to v2

v1 (tag `v1`) failed most gates because its models did not interpolate between the training values of Ur. v2 keeps every v1 gate unchanged and reuses every v1 CFD run. It adds a physics-structured ROM, fixes the filter and adds 4 training runs for a separate data ablation. All v2 settings were chosen on training runs only and frozen before the single evaluation on the test and truth runs (docs/DECISIONS.md).

| id | criterion (E1: v1 POD-LSTM, v2 phase-amplitude) | target | v1 | v2, 8 values | 
|---|---|---|---|---|
| E0-St | fixed cylinder St vs reference 0.165 | within 3 % | 0.1681 (1.9 %) (pass) | 0.1681 (1.9 %) (pass) | 
| E0-CD_mean | fixed cylinder mean CD vs reference 1.327 | within 5 % | 1.3863 (4.5 %) (pass) | 1.3863 (4.5 %) (pass) | 
| E0-CL_rms | fixed cylinder RMS CL vs reference 0.2285 | within 5 % | 0.2439 (6.7 %) (FAIL) | 0.2439 (6.7 %) (FAIL) | 
| E0-fixed_mesh-St | fixed, mesh: change in St | < 1 % | 0.48 % (pass) | 0.48 % (pass) | 
| E0-fixed_mesh-CD_mean | fixed, mesh: change in CD_mean | < 2 % | 0.21 % (pass) | 0.21 % (pass) | 
| E0-fixed_time-St | fixed, time step: change in St | < 1 % | 0.15 % (pass) | 0.15 % (pass) | 
| E0-fixed_time-CD_mean | fixed, time step: change in CD_mean | < 2 % | 0.26 % (pass) | 0.26 % (pass) | 
| E0-free_mesh-f | free, mesh: change in f | < 1 % | 0.00 % (pass) | 0.00 % (pass) | 
| E0-free_mesh-CD_mean | free, mesh: change in CD_mean | < 2 % | 2.59 % (FAIL) | 2.59 % (FAIL) | 
| E0-free_mesh-A_mean | free, mesh: change in A_mean | < 3 % | 3.83 % (FAIL) | 3.83 % (FAIL) | 
| E0-free_time-f | free, time step: change in f | < 1 % | 0.10 % (pass) | 0.10 % (pass) | 
| E0-free_time-CD_mean | free, time step: change in CD_mean | < 2 % | 1.92 % (pass) | 1.92 % (pass) | 
| E0-free_time-A_mean | free, time step: change in A_mean | < 3 % | 4.97 % (FAIL) | 4.97 % (FAIL) | 
| E0-mesh-quality | moving mesh at peak displacement | non-orth <= 70, skewness <= 4 | 48.4, 0.53 (pass) | 48.4, 0.53 (pass) | 
| E0-lockin | lock-in band exists (f/f_n near 1) | |f/f_n - 1| <= 0.1 on >= 2 Ur | [4.4, 7.3] (pass) | [4.4, 7.3] (pass) | 
| E0-peak | peak A/D vs literature | 0.44 to 0.66 | 0.627 at Ur = 4.8 (pass) | 0.627 at Ur = 4.8 (pass) | 
| E1-field5 | field error at 5 cycles (pod_lstm, interp, median) | <= 10 % | 100.1 % (FAIL) | 69.8 % (FAIL) | 
| E1-amp | y amplitude error (first 10 cycles) | <= 5 % | 44.3 % (FAIL) | 3.8 % (pass) | 
| E1-freq | y frequency error (first 10 cycles) | <= 2 % | 4.54 % (FAIL) | 2.19 % (FAIL) | 
| E2-T1-ratio | T1: EnKF / open-loop field error, cycle 10 to 11 | <= 0.5 | 0.632 (FAIL) | 1.143 (FAIL) | 
| E2-T1-ur | T1: Ur error, cycle 10 to 11 | <= 5 % | 4.23 % (pass) | 1.38 % (pass) | 
| E2-T1-cover | T1: 90 % Ur interval contains truth at 10 cycles | >= 80 % of seeds | 45 % (FAIL) | 100 % (pass) | 
| E2-T2-lag | T2: re-convergence to within 5 % of the new Ur | <= 10 cycles | not re-converged (median over seeds) (FAIL) | 26.6 cycles (FAIL) | 
| E2-cover-y | coverage of y, 90 % nominal (T1, 20 seeds) | 75 % to 97 % | 67.2 % (FAIL) | 99.9 % (FAIL) | 

E0 is the same CFD in both versions. The v2 columns for E1 and E2 are the phase-amplitude ROM and its twin.

What changed and what it fixed:

- **Phase-amplitude ROM.** Each POD coefficient, y and each probe is a Fourier series in a phase that advances at f(Ur); magnitudes, angles, means and f are interpolated across Ur with Gaussian processes, in a streamwise coordinate scaled by f. At unseen Ur (median of four cases) the amplitude error falls from 44.3 % (v1 POD-LSTM) to 3.8 % and the frequency error from 4.54 % to 2.19 %; the field error after five cycles falls from 100 % to 70 % (54 % phase-aligned), still far above the 10 % gate.
- **Random walk on Ur, RTPS, N = 100, angle-aware phase updates.** Tuned on a stitched training step. With the POD-LSTM unchanged, this alone brings the Ur interval to contain the truth in 100 % of seeds (v1: 45 %) and the y coverage to 86 % (v1: 67 %), but not the step: the POD-LSTM twin still re-converges in only 5 % of the seeds.
- **Both together (phase-amplitude twin).** After the step of T2 the twin re-converges in 100 % of the seeds (v1: 5 %), with a median lag of 26.6 cycles against the target of 10, and its field error after the spin-up is 30 % against 106 % for its open-loop model (v1 twin: 232 %). On T3 it is 44 % against 105 % (v1: 319 %). Ur on T1 is within 1.4 %.

Data against method (interpolation ROM error after five cycles; twin metrics on T1 and T2):

| configuration | ROM field error, 5 cycles | T1 twin/open-loop ratio | T1 Ur error | T2 lag (cycles) | T2 Ur tracking error | T1 y coverage |
|---|---|---|---|---|---|---|
| v1: POD-LSTM, v1 filter, 8 values | 100 % | 0.63 | 4.2 % | not re-converged | 33 % | 67 % |
| POD-LSTM, v2 filter, 8 values | 100 % | 0.64 | 4.8 % | not re-converged | 29 % | 86 % |
| phase-amplitude, v2 filter, 8 values | 70 % | 1.14 | 1.4 % | 26.6 | 11 % | 100 % |

Still failing, plainly:

- The field error at unseen Ur (70 % after five cycles) is far above 10 %, and the frequency error (2.19 %) just misses 2 %. The ROM is weakest at the edges of the lock-in band, where the response beats and the amplitude changes steeply (figure 8).
- The T1 ratio fails for the phase-amplitude twin (1.14): its open-loop model is already good at the constant Ur of T1 (27 % error), and the twin, which starts without knowing the state or Ur, does not beat it (31 %).
- The T2 lag (26.6 cycles) misses the target. The gate counts the time after which the estimate stays within 5 % of the new Ur to the end of the run; in the seed of figure 9 the estimate reaches the new value within a few cycles, but its fluctuations leave the 5 % band again for a long time.
- Coverage of y on T1 is now too wide (99.9 %): the observation error adds the training residual of the periodic fit to the sensor noise, and at the constant Ur of T1, where the periodic model fits well, that makes the intervals too wide.
- Below lock-in Ur is not identifiable: the cylinder barely moves and the readings look alike from Ur = 3 to 10 (figure 9, before the step).

![v2 twin on the step change T2](results/figures/fig9_v2_t2.png)

*v2 phase-amplitude twin on T2. The headline figure below is kept from v1, because v2 does not meet the re-convergence gate.*

![v2 ROM](results/figures/fig8_v2_rom.png)

*Gaussian-process interpolation of the response across Ur with two standard deviations, and the closed-loop field error at unseen Ur (dashed: phase-aligned).*

## Motivation

Deep-learning reduced-order models (DL-ROMs) predict unsteady flow and fluid-structure interaction orders of magnitude faster than CFD. Run on their own predictions, they drift: phase and amplitude errors grow over long rollouts. They also cannot see a change in the real system, such as a new flow speed. A digital twin needs a model that is corrected by measurements, estimates the operating condition and reports how uncertain it is. This repository tests that idea on a small, fully controlled problem: vortex-induced vibration (VIV) of a cylinder at a Reynolds number of 100.

## Headline result

![Twin on the step change T2](results/figures/fig5_e2_t2.png)

*T2: the reduced velocity steps from 4.00 into the lock-in band. Truth (synthetic: a CFD run no model saw), the open-loop ROM that keeps the initial Ur, and the EnKF twin with 90 % bands.*

### Gates (targets frozen before training)

| id | criterion | target | value | status |
|---|---|---|---|---|
| E0-St | fixed cylinder St vs reference 0.165 | within 3 % | 0.1681 (1.9 %) | pass |
| E0-CD_mean | fixed cylinder mean CD vs reference 1.327 | within 5 % | 1.3863 (4.5 %) | pass |
| E0-CL_rms | fixed cylinder RMS CL vs reference 0.2285 | within 5 % | 0.2439 (6.7 %) | FAIL |
| E0-fixed_mesh-St | fixed, mesh: change in St | < 1 % | 0.48 % | pass |
| E0-fixed_mesh-CD_mean | fixed, mesh: change in CD_mean | < 2 % | 0.21 % | pass |
| E0-fixed_time-St | fixed, time step: change in St | < 1 % | 0.15 % | pass |
| E0-fixed_time-CD_mean | fixed, time step: change in CD_mean | < 2 % | 0.26 % | pass |
| E0-free_mesh-f | free, mesh: change in f | < 1 % | 0.00 % | pass |
| E0-free_mesh-CD_mean | free, mesh: change in CD_mean | < 2 % | 2.59 % | FAIL |
| E0-free_mesh-A_mean | free, mesh: change in A_mean | < 3 % | 3.83 % | FAIL |
| E0-free_time-f | free, time step: change in f | < 1 % | 0.10 % | pass |
| E0-free_time-CD_mean | free, time step: change in CD_mean | < 2 % | 1.92 % | pass |
| E0-free_time-A_mean | free, time step: change in A_mean | < 3 % | 4.97 % | FAIL |
| E0-mesh-quality | moving mesh at peak displacement | non-orth <= 70, skewness <= 4 | 48.4, 0.53 | pass |
| E0-lockin | lock-in band exists (f/f_n near 1) | |f/f_n - 1| <= 0.1 on >= 2 Ur | [4.4, 7.3] | pass |
| E0-peak | peak A/D vs literature | 0.44 to 0.66 | 0.627 at Ur = 4.8 | pass |
| E1-field5 | field error at 5 cycles (pod_lstm, interp, median) | <= 10 % | 100.1 % | FAIL |
| E1-amp | y amplitude error (first 10 cycles) | <= 5 % | 44.3 % | FAIL |
| E1-freq | y frequency error (first 10 cycles) | <= 2 % | 4.54 % | FAIL |
| E2-T1-ratio | T1: EnKF / open-loop field error, cycle 10 to 11 | <= 0.5 | 0.632 | FAIL |
| E2-T1-ur | T1: Ur error, cycle 10 to 11 | <= 5 % | 4.23 % | pass |
| E2-T1-cover | T1: 90 % Ur interval contains truth at 10 cycles | >= 80 % of seeds | 45 % | FAIL |
| E2-T2-lag | T2: re-convergence to within 5 % of the new Ur | <= 10 cycles | not re-converged (median over seeds) | FAIL |
| E2-cover-y | coverage of y, 90 % nominal (T1, 20 seeds) | 75 % to 97 % | 67.2 % | FAIL |

## Findings

**Verification (partly failed).** On the fixed cylinder the production setting (medium mesh, dt = 0.01 D/U) gives St = 0.1681 and mean CD = 1.386, within 1.9 % and 4.5 % of the unconfined benchmark midpoints, and RMS CL = 0.244, 6.7 % above its reference (limit 5 %: failed; the 5 % blockage raises both force coefficients). The fixed-cylinder mesh and time-step checks pass (St changes by 0.48 % and 0.15 %). On the freely vibrating cylinder inside lock-in the response frequency is converged (0.00 %, 0.10 %), but the amplitude is not: A/D changes by 3.8 % on the finer mesh and by 5.0 % with half the time step, above the 3 % limit. The loosely coupled scheme makes the energy transfer depend on the time step; absolute amplitudes carry an uncertainty of about that size. Across Ur the response shows a lock-in band (f/f_n near one for Ur from 4.4 to 7.3 among the training runs) with a peak A/D of 0.627 at Ur = 4.8, inside the literature range widened by the stated tolerance (0.44 to 0.66).

**ROMs: accurate where Ur was seen, not between.** On held-out time of the training runs (post hoc), the pod_lstm field error after 5 cycles is 7.1 % with an amplitude error of 0.8 %. At the interpolation values of Ur, which no model saw, every model fails the gates: the better DL-ROM (pod_lstm) has a median field error of 37.6 % after one cycle and 100.1 % after five, an amplitude error of 44.3 % and a frequency error of 4.54 %. With 8 training values the LSTMs learn each training trajectory but do not interpolate the sharp dependence of amplitude and frequency on Ur inside lock-in. DMD, one operator per training run used at the nearest Ur, is the most accurate model at a training Ur (1.9 %, post hoc) and the least accurate between them (132.2 % after five cycles). The extrapolation cases lie far outside lock-in, where the cylinder barely moves and the wake changes little with Ur, so their errors are lower (15.6 % after five cycles) but their amplitude errors are large (55.0 %). Errors of a few tens of per cent after one cycle mean that long-horizon drift is not the main problem here; the conditioning on Ur is.

**Twin accuracy on a constant Ur (T1).** Starting with no knowledge of the state or of Ur, the twin's field error over cycle 10 to 11 is 66.9 % against 105.8 % for the open-loop model, which starts from the true state and knows Ur: a ratio of 0.63 (target 0.5, failed). It estimates Ur to within 4.2 % (passed).

**Through a change (T2, T3): observed signals yes, field no.** The open-loop model keeps the initial Ur and stays in the low-amplitude state. The twin follows the growth of the displacement and the probe signal after the step (headline figure), but the wake field it infers is worse than the open-loop field: averaged after the spin-up, the field error is 232 % against 118 % open loop on T2, and 319 % against 109 % on T3. With a wrong Ur, the analysis fits the observed signals with a latent state that the ROM decodes to a wake of the wrong amplitude and shape (errors above one mean more than a phase error). On T1 the twin's field error after the spin-up is 73 % against 109 % open loop.

**Parameter tracking (T2, T3).** The twin does not track the step or the ramp in Ur: after the step the ensemble-mean Ur stays within the tolerance to the end of the run in only 5 % of the seeds, and the mean tracking error is 33 % for T2 and 39 % for T3. Below lock-in (the first part of both runs) the estimate settles near the lowest training value instead of the true Ur, where the ROM's dynamics are least distinct.

**Virtual sensing.** With wake pressure probes only (no displacement), the field error after ten cycles falls from 95 % with 2 probes to 55 % with 8; a single probe is not enough and the filter diverges (441 %).

**Calibration.** At 90 % nominal, the predictive intervals cover 67 % of the y readings and 50 % of the probe readings on T1, and the Ur interval contains the truth at cycle ten in 45 % of the seeds: the ensemble is overconfident. On T2 and T3 coverage collapses (y: 22 %, 14 %). A larger ensemble helps: with N = 100 the y coverage is 76 % and the Ur error 2.4 %.

**Speed.** One twin step (forecast of 50 members and the analysis) takes 36 ms on one CPU core, against 4.2 s for the CFD to advance the same 0.3 D/U: a real-time factor of 8.4 for the twin and 0.071 for the CFD (with D/U = 1 s).

**What this shows.** On a constant Ur the twin does what a twin should, within its model's limits: it keeps the observed quantities on track, holds the field error below the open-loop error and recovers Ur to a few per cent. Through a change in Ur it still follows the measured signals, but neither the field nor Ur. Data assimilation cannot make up for a reduced-order model that does not represent the dependence on the parameter it is asked to estimate. With the downscaled training set (8 values of Ur), that is the binding limitation of this proof of concept.

## What was done

1. **CFD (E0).** OpenFOAM 12, laminar, Re = U D / nu = 100. The cylinder moves only across the stream on a linear spring: mass ratio m* = m / (rho pi D^2 / 4) = 10, damping ratio zeta = 0. The reduced velocity Ur = U / (f_n D), with f_n the natural frequency in vacuum, is varied by the spring stiffness. Verified against fixed-cylinder benchmarks, with mesh and time-step checks on a fixed and a freely vibrating cylinder.
2. **Data.** Training runs at 8 values of Ur, 4 interpolation and 2 extrapolation test runs, and three twin truth runs (constant Ur, a step and a ramp). Vorticity, u and v are sampled every 0.3 D/U on a grid that moves with the cylinder.
3. **ROMs (E1).** DMD, POD-LSTM and CAE-LSTM, trained with teacher forcing and then rollout training, judged on closed-loop rollouts from a common warm-up.
4. **Twin (E2).** A stochastic EnKF written in NumPy. Each member carries its own ROM state including the LSTM memory; Ur is part of the estimated state. Spread is kept by relaxation to prior spread, tuned on a training run only.

Details: [docs/METHODS.md](docs/METHODS.md). Every choice and deviation: [docs/DECISIONS.md](docs/DECISIONS.md). Code tour: [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md). All numbers: [docs/RESULTS_SUMMARY.md](docs/RESULTS_SUMMARY.md).

## Reproduce

Prerequisites: Linux, [uv](https://docs.astral.sh/uv/), and for new CFD runs OpenFOAM 12 (openfoam.org). Trained weights are in `data/models/`; the sampled CFD arrays are a release asset.

```bash
make data      # download the sampled CFD arrays (needed for make all)
make all       # E0, campaign (cached), E1, E2, report
make report    # figures, results/summary.json, README and RESULTS_SUMMARY
make test      # unit and integration tests (no OpenFOAM)
```

Measured run times on one laptop CPU (Intel i7-6820HQ, 2 cores, 3 concurrent runs):

| stage | time |
|---|---|
| one CFD run (mean of recorded runs, solver CPU time, three runs sharing two cores) | 118 min |
| all recorded CFD runs (solver time) | 27.5 h |
| POD-LSTM training | 7.5 min |
| CAE training, all latent candidates | 57.6 min |
| CAE-LSTM training | 7.0 min |
| one twin step (N = 50) | 35.9 ms |

## Limitations

- The ROMs were trained on 8 values of Ur (downscaled from the planned twelve for the compute budget) and do not interpolate between them; this limits every twin result.
- The fluid-structure coupling is loose (one motion update per time step); the lock-in amplitude changes by a few per cent with the time step and the mesh (E0).

- 2D laminar flow at Re = 100: no turbulence and no three-dimensional wake.
- One degree of freedom (transverse motion only).
- Synthetic sensors with white Gaussian noise; the twin's truth is a CFD run with the same mesh, solver and sampling as the training data, so there is no model-form error between twin and truth apart from the ROM's own.
- The flow speed change of T2 and T3 is realised as a stiffness change at fixed Re (see DECISIONS).
- The body-frame sampling simplification: fields are interpolated at points that move with the cylinder; the frame is non-inertial.
- Extrapolation outside the training range of Ur is weak.
- The mesh was checked at a limited number of points (one fixed-cylinder case and one free-vibration case in lock-in).
- 5 % blockage, as specified; it raises the force coefficients above unconfined benchmark values.

## Next steps

- Denser sampling of Ur in the lock-in band, and ROMs whose dependence on Ur is regularised or physics-informed, so that they interpolate; then repeat the twin experiments.
- Strong (implicit) fluid-structure coupling to remove the time-step dependence of the amplitude.

- Higher Reynolds numbers with turbulence models or LES.
- Two degrees of freedom and 3D flow.
- Real sensor data from a towing tank or the field.
- Physics-guided or graph-based ROMs on unstructured meshes.
- Twins of marine structures and propellers.
- Control using the twin.

## References

- Akber, S., DeGroot, C.T. and Siddiqui, K. (2023). Numerical investigation of thermo-fluid behaviour in a channel with PCM-filled columns. International Journal of Thermal Sciences 191, 108354. https://doi.org/10.1016/j.ijthermalsci.2023.108354
- Bengio, S., Vinyals, O., Jaitly, N. and Shazeer, N. (2015). Scheduled sampling for sequence prediction with recurrent neural networks. Advances in Neural Information Processing Systems 28.
- Bukka, S.R., Gupta, R., Magee, A.R. and Jaiman, R.K. (2021). Assessment of unsteady flow predictions using hybrid deep learning based reduced-order models. Physics of Fluids 33, 013601. https://doi.org/10.1063/5.0030137
- Evensen, G. (2009). Data Assimilation: The Ensemble Kalman Filter, 2nd ed. Springer. https://doi.org/10.1007/978-3-642-03711-5
- Burgers, G., van Leeuwen, P.J. and Evensen, G. (1998). Analysis scheme in the ensemble Kalman filter. Monthly Weather Review 126, 1719-1724. https://doi.org/10.1175/1520-0493(1998)126<1719:ASITEK>2.0.CO;2
- Facchinetti, M.L., de Langre, E. and Biolley, F. (2004). Coupling of structure and wake oscillators in vortex-induced vibrations. Journal of Fluids and Structures 19, 123-140. https://doi.org/10.1016/j.jfluidstructs.2003.12.004
- Gupta, R. and Jaiman, R.K. (2022). A hybrid partitioned deep learning methodology for moving interface and fluid-structure interaction. Computers and Fluids 233, 105239. https://doi.org/10.1016/j.compfluid.2021.105239
- Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. Neural Computation 9, 1735-1780. https://doi.org/10.1162/neco.1997.9.8.1735
- Khalak, A. and Williamson, C.H.K. (1999). Motions, forces and mode transitions in vortex-induced vibrations at low mass-damping. Journal of Fluids and Structures 13, 813-851. https://doi.org/10.1006/jfls.1999.0236
- Leontini, J.S., Thompson, M.C. and Hourigan, K. (2006). The beginning of branching behaviour of vortex-induced vibration during two-dimensional flow. Journal of Fluids and Structures 22, 857-864. https://doi.org/10.1016/j.jfluidstructs.2006.04.003
- Menon, K. and Mittal, R. (2021). On the initiation and sustenance of flow-induced vibration of cylinders: insights from force partitioning. Journal of Fluid Mechanics 907, A37. https://doi.org/10.1017/jfm.2020.854
- Placzek, A., Sigrist, J.-F. and Hamdouni, A. (2009). Numerical simulation of an oscillating cylinder in a cross-flow at low Reynolds number: forced and free oscillations. Computers and Fluids 38, 80-100. https://doi.org/10.1016/j.compfluid.2008.01.007
- Qu, L., Norberg, C., Davidson, L., Peng, S.-H. and Wang, F. (2013). Quantitative numerical analysis of flow past a circular cylinder at Reynolds number between 50 and 200. Journal of Fluids and Structures 39, 347-370. https://doi.org/10.1016/j.jfluidstructs.2013.02.007
- Schmid, P.J. (2010). Dynamic mode decomposition of numerical and experimental data. Journal of Fluid Mechanics 656, 5-28. https://doi.org/10.1017/S0022112010001217
- Singh, S.P. and Mittal, S. (2005). Vortex-induced oscillations at low Reynolds numbers: hysteresis and vortex-shedding modes. Journal of Fluids and Structures 20, 1085-1104. https://doi.org/10.1016/j.jfluidstructs.2005.05.011
- Tu, J.H., Rowley, C.W., Luchtenburg, D.M., Brunton, S.L. and Kutz, J.N. (2014). On dynamic mode decomposition: theory and applications. Journal of Computational Dynamics 1, 391-421. https://doi.org/10.3934/jcd.2014.1.391
- Whitaker, J.S. and Hamill, T.M. (2012). Evaluating methods to account for system errors in ensemble data assimilation. Monthly Weather Review 140, 3078-3089. https://doi.org/10.1175/MWR-D-11-00276.1
- Williamson, C.H.K. (1988). Defining a universal and continuous Strouhal-Reynolds number relationship for the laminar vortex shedding of a circular cylinder. Physics of Fluids 31, 2742-2744. https://doi.org/10.1063/1.866978
- Williamson, C.H.K. (1996). Vortex dynamics in the cylinder wake. Annual Review of Fluid Mechanics 28, 477-539. https://doi.org/10.1146/annurev.fl.28.010196.002401

## Acknowledgements

The CFD model uses OpenFOAM 12 (The OpenFOAM Foundation): the incompressibleFluid solver module, the sixDoFRigidBodyMotion motion solver, blockMesh, mapFields and checkMesh. The reduced-order models and the twin are written in Python with PyTorch (LSTMs and the convolutional autoencoder), NumPy and SciPy (POD, DMD, the ensemble Kalman filter, interpolation and signal analysis), scikit-learn, pandas and Matplotlib (figures). Jinja2 renders the OpenFOAM case templates and the generated documents, PyYAML reads the configuration, Typer provides the command-line interface and threadpoolctl fixes the linear-algebra thread count. The environment is managed with uv; tests use pytest, linting and formatting use Ruff, and GitHub Actions runs both on every push. The simulations ran on Ubuntu 24.04 under WSL2. Benchmark values and literature ranges are taken from the sources listed under References.

## License

MIT, see [LICENSE](LICENSE).
