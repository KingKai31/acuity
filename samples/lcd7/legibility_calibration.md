# lcd7 legibility calibration

Data: `acuity.families.lcd7.calibrate.collect(500)` (root seed 2026). Knobs per scene are uniform
over the KNOB_SPECS ranges (log-uniform for size_px and contrast). 1500 fields; 986 produced a
reading (873 correct, 113 wrong); the other 514 were undecodable (margin 0, never published).

Per-field margin = min |darkness - midpoint| / (lit - unlit) over the field's segments.

| decodes | n | min | p10 | p25 | p50 | p75 | p90 | p99 | max |
|---|---|---|---|---|---|---|---|---|---|
| correct | 873 | 0.0269 | 0.1883 | 0.3166 | 0.4288 | 0.4719 | 0.4867 | 0.4956 | 0.4967 |
| wrong | 113 | 0.0280 | 0.0500 | 0.0675 | 0.1052 | 0.1448 | 0.1922 | 0.2393 | 0.2576 |

Largest wrong margin: 0.25764 (set 0.2576, now 0.2268, time 0.2213). Above it accuracy is 100%.
With the 1.5 safety factor: **legibility_margin = 0.3865**. At that value 538 of 873 correct
fields are kept (62%) and 0 wrong ones.

Out-of-sample check, `collect(5000, 7)`: 9589 readings, 1174 wrong, largest wrong margin 0.3318,
so 0.3865 still admits no wrong reading (headroom 1.16x, not 1.5x).

Clean renders, 200 scenes (600 fields) per size, default style sampling:

| size_px | decode accuracy | correct and >= 0.3865 |
|---|---|---|
| 6 | 100% | 0% |
| 8 | 100% | 33.3% |
| 10 | 100% | 87.0% |
| 12 | 100% | 99.5% |
| 16, 24, 32, 64 | 100% | 100% |
