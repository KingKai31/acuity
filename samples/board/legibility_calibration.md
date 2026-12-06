# Board legibility calibration

500 scenes, knobs uniform over KNOB_SPECS (log-uniform where log_scale), rng seed 20261205, scene seeds 10000+i. Unit: one field (6 rows x 4 columns).
Reproduce: `python -m acuity.families.board.calibrate`.

| margin | n | p0 | p5 | p25 | p50 | p75 | p95 | p99 | p100 |
|---|---|---|---|---|---|---|---|---|---|
| correct | 8135 | 0.0000 | 0.0000 | 0.0000 | 0.0319 | 0.0557 | 0.1603 | 0.2658 | 0.4284 |
| incorrect | 3865 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0007 | 0.0031 | 0.0180 |

- Largest incorrect margin: 0.01798
- Smallest margin with 100% decode accuracy at or above it: 0.01805
- legibility_margin = that x 1.5, rounded up: **0.0271**
- Correct fields at or above it: 57.7%; incorrect: 0.0%

The closest clean glyph pair (O/Q) scores a margin near 0.034, so the threshold must
stay below that. Two decoder choices make this possible:

- Templates are blurred by the best-fitting sigma from a fixed bank.
- A cell whose winning score is below 0.9 gets margin 0.

With sharp templates and no score floor, the same rule gave 0.47 and rejected every task.
