# Riemann-CTT Reservoir vs plain RMS — car diagnostics test, 2026-12-21

Promised protocol (posted publicly before running): public labelled-fault
vehicle data, train on healthy only, detection lead time vs RMS and fault
isolation reported separately, no cherry-picking, publish even if it loses.
It mostly lost. Numbers below are as measured.

## Dataset

EngineFaultDB (Vergara et al., IEEE Access 2023, DOI 10.1109/ACCESS.2023.3331316):
55,999 samples from a real C14NE spark-ignition engine under laboratory
conditions, 14 variables, labels: 0 = no fault (16,000), 1 = rich mixture
(10,998), 2 = lean mixture (15,000), 3 = low voltage (14,001).
Source: https://github.com/leoxthomas/EngineFaultDB — GPL-3.0, freely
available for academic and industrial use. The script downloads the CSV;
no dataset files are redistributed here.

Honest caveats, up front:

- This is laboratory engine data, not on-road OBD-II logs. Channels used
  (MAP, RPM, CO, Lambda) are OBD-II-obtainable; dyno channels excluded.
- No timestamps and no fault-onset markers. There is no true pre-fault
  lead time to measure. Detection delay is in samples on spliced
  healthy→fault sequences, and the splice discontinuity itself inflates
  residual-based scores — treat delay numbers as optimistic for Riemann.
- Classes are contiguous blocks recorded at different operating points.
  Chronological/blocked splits therefore test drift robustness, and
  lean/low-voltage blocks run at higher RPM/speed than healthy. This is
  exactly the regime-shift failure mode predicted before the test.

## Method

- Healthy block split chronologically: train 8,000 / validation 4,000 /
  test 4,000. Fault blocks: first half isolation centroids, second half test.
- Riemann: v0.8.1 Single reservoir (NumPy port), one-step ridge readout per
  channel trained on healthy segments only; window score = mean log
  residual-RMSE ratio vs healthy residual scale. Windows of 120 samples,
  25 windows per class.
- RMS baseline: window RMS of healthy-standardised channels, same windows,
  same log aggregation.
- Thresholds: 95th percentile of healthy validation windows, both methods.
- Isolation: nearest centroid of per-channel profile (supervised centroids;
  detection itself is healthy-only). Chance = 33%.

## Detection (alarm rate, 25 windows/class)

| Class | Riemann | RMS |
|---|---|---|
| No fault (false alarms) | 0.08 (2 episodes) | 0.00 |
| Rich mixture | 0.28 | **0.48** |
| Lean mixture | 0.00 | 0.00 |
| Low voltage | 0.00 | 0.00 |

Median scores tell the story: lean (0.759) and low-voltage (0.756) windows
score *below* healthy test windows (0.897) under Riemann, and about equal
under RMS (0.764/0.775 vs 0.796). Those faults are steady operating-point
offsets, not dynamical anomalies — a one-step residual model finds them
*more* predictable than healthy driving, not less.

## Detection delay (spliced healthy→fault, 6 trials/fault, samples)

| Fault | Riemann detected | RMS detected | Median delay |
|---|---|---|---|
| Rich mixture | 5/6 | 3/6 | 50 both |
| Lean mixture | 2/6 | 0/6 | 50 (Riemann) |
| Low voltage | 2/6 | 0/6 | 50 (Riemann) |

Riemann reacts to the splice transient where RMS does not. This is partly
an artefact of splicing — a real fault onset is usually gradual — so this
is the weakest evidence in the table, not the strongest.

## Isolation (accuracy, chance 33%)

| Fault | Riemann | RMS |
|---|---|---|
| Rich mixture | 0.32 | **0.48** |
| Lean mixture | 0.48 | **0.56** |
| Low voltage | 0.00 | **0.28** |
| Overall | 0.267 | **0.440** |

Riemann isolation is below chance overall. RMS profile isolation is poor
but better. Neither is a diagnostic tool on this data.

## Verdict

On steady-state mixture/voltage faults in blocked laboratory data,
Riemann-CTT Reservoir does **not** beat a plain RMS threshold: worse
detection on the one detectable fault, equal failure on the other two,
more false alarms, and below-chance isolation. Its only edge is reacting
to abrupt transitions in spliced sequences, which may not survive gradual
real onsets.

This matches the pre-test diagnosis: fixed-resonator residual methods
detect dynamical change, not steady offsets, and drift/regime shift breaks
them first. A useful car-diagnostics version needs operating-point
conditioning (residuals relative to RPM/load regime), not just a better
reservoir. Next test, if any: regime-conditioned residuals on the same
protocol. Until then, no car-diagnostics claim is made for Riemann.

Reproduce: `python3 run_test.py` (downloads the dataset; needs NumPy and
the reservoir port from SimoesCTT/riemann-ctt-api on the path — see script).
Raw output: `results.json`.
