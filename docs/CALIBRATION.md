# Psychophysics calibration

Residual under-coverage of the threshold CI: accepted by plan owner 5 Dec.

CI: parametric BCa bootstrap, B=200; acceleration from a leave-one-trial-out jackknife of the
observed trials. Simulation: blur_sigma scale, alpha_u uniform on [2, 4], gamma 0, lam 0.02,
2-down/1-up, start 0.5, initial step 1.6, min step 0.2, 200 runs per row, seed [777, run].
Nominal coverage 0.95; target 0.90; Monte Carlo standard error about 0.025.

| beta_u | trials | coverage | truth below CI | truth above CI | fit bias_u | staircase bias_u |
|---|---|---|---|---|---|---|
| 0.4 | 60 | 0.855 | 0.080 | 0.065 | +0.008 | -0.036 |
| 0.4 | 80 | 0.885 | 0.070 | 0.045 | -0.001 | -0.037 |
| 0.8 | 60 | 0.830 | 0.070 | 0.100 | -0.005 | -0.074 |
| 0.8 | 80 | 0.805 | 0.090 | 0.105 | -0.009 | -0.067 |

The 0.90 target is missed at both slopes. At beta_u 0.8 coverage stays below 0.85 up to the
80-trial limit. Treat reported 95% intervals as roughly 80-89% intervals.

The selftest gate stays at 0.85. It runs 40 runs at beta_u 0.4 with 80 trials only (observed
0.925, which is above the 200-run estimate of 0.885), so it does not test high-beta coverage.
