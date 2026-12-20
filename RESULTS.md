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

## Follow-up: regime-conditioned residuals, 2026-12-21

Same dataset, splits, windows, threshold rule (95th percentile of healthy
validation) and RMS baseline as above. Two conditioned variants added;
both reported, neither cherry-picked.

Regime channels: RPM and TPS (load). Monitored channels: MAP, CO, Lambda
(RPM moves from monitored to regime input in the conditioned variants).

- **Riemann regime-conditioned (exogenous reservoir):** reservoirs driven
  by RPM (seed 0) and TPS (seed 1); ridge readouts trained on healthy
  segments only predict each monitored channel contemporaneously.
  Residual = actual − regime-expected value, so a steady fault offset the
  regime does not explain stays in the residual instead of being predicted
  away by the channel's own history.
- **Regime-bin control (non-reservoir):** 3×3 RPM×TPS bins from
  healthy-train quantiles; residual = actual − healthy conditional mean in
  bin, scaled by healthy within-bin RMS. One bin had a single healthy-train
  sample and fell back to global healthy statistics (bin counts in
  `results.json`).

### Detection (alarm rate, 25 windows/class)

| Class | Riemann unconditioned | Riemann regime-conditioned | Regime-bin control | RMS |
|---|---|---|---|---|
| No fault (false alarms) | 0.08 | 0.08 | 0.00 | **0.00** |
| Rich mixture | 0.28 | **0.48** | **0.48** | **0.48** |
| Lean mixture | 0.00 | **0.28** | 0.00 | 0.00 |
| Low voltage | 0.00 | **0.28** | 0.00 | 0.00 |

Conditioning works for detection, partially. Rich mixture now ties RMS
(0.48 vs 0.28 unconditioned), and lean/low-voltage — invisible to both
unconditioned Riemann and RMS — alarm at 0.28. Their median conditioned
scores (2.446 / 2.461) now sit *above* healthy test windows (2.342),
reversing the below-healthy ordering that diagnosed the failure. The cost:
false alarms stay at 0.08 where RMS has none, and 0.28 is detection, not
reliability. The regime-bin control does **not** fix lean/low-voltage
(median scores 0.660/0.658, still below healthy 1.066): coarse bin means
absorb the offset, the reservoir's regime-conditional expectation does not.

Caveat on scale: healthy-train residual scales for MAP/CO are tiny
(0.063/0.055 of a standard deviation — near-deterministic contemporaneous
relations in this laboratory data), so conditioned scores are large in
absolute terms and drift-sensitive; the validation-set threshold is what
keeps false alarms at 0.08. On noisier on-road data this margin will shrink.

### Detection delay (spliced healthy→fault, 6 trials/fault)

| Fault | Riemann unconditioned | Riemann regime-conditioned | RMS |
|---|---|---|---|
| Rich mixture | 5/6 | 3/6 | 3/6 |
| Lean mixture | 2/6 | 0/6 | 0/6 |
| Low voltage | 2/6 | 1/6 | 0/6 |

Conditioning does not help spliced-onset delay — the unconditioned model's
edge there was splice-transient reaction, and the conditioned threshold is
higher. As before, this is the weakest evidence in the test.

### Isolation (accuracy, chance 33%)

| Fault | Riemann unconditioned | Riemann regime-conditioned | Regime-bin control | RMS |
|---|---|---|---|---|
| Rich mixture | 0.32 | **0.48** | 0.32 | **0.48** |
| Lean mixture | 0.48 | 0.48 | 0.20 | **0.56** |
| Low voltage | 0.00 | 0.20 | **0.52** | 0.28 |
| Overall | 0.267 | 0.387 | 0.347 | **0.440** |

Isolation improves from below chance (0.267) to above it (0.387) but still
loses to RMS profile isolation (0.440). Low-voltage isolation remains poor
(0.20) under the conditioned reservoir.

### Updated verdict

Regime conditioning is the right fix for the diagnosed failure and the
numbers move the right way: detection ties RMS on rich mixture and beats
everything else on the two steady-offset faults, isolation rises above
chance. It does not make Riemann the winner — RMS still has zero false
alarms and better isolation, conditioned detection of lean/low-voltage is
only 0.28, and spliced delay got worse. Honest claim, updated: with
RPM/load-conditioned residuals Riemann detects steady mixture/voltage
offsets that RMS and unconditioned residuals miss entirely, at a false-alarm
cost; it is not yet a diagnostic tool, and on-road data with gradual onsets
remains the untested case.
