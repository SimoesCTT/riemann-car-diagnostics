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

## On-road gradual-degradation test: SCANIA Component X, 2026-12-21

Dataset search first, as promised: EngineAD (25 commercial vehicles,
expert labels) is available only upon request, not direct download; ROAD
is CAN intrusion attacks on a dynamometer, not degradation. The genuinely
public, direct-download, on-road gradual-degradation set is SCANIA
Component X (Kharazian et al., Scientific Data 2025; Swedish National Data
Service, DOI 10.5878/bnh5-ka77, CC BY 4.0): operational counter/histogram
readouts from a real truck fleet, repair records for one anonymised engine
component. Validation segment used (5,046 vehicles, 196,227 readouts);
each vehicle's last readout is randomly placed and labelled by
time-to-failure window: class 0 = >48 time_step / no failure in window
(4,910), 1 = 48-24 (16), 2 = 24-12 (14), 3 = 12-6 (30), 4 = 6-0 (76).

Caveats: variable names are anonymised, so no RPM/load regime channel can
be identified; regime here is usage intensity (log dt + total counter
increment rate). Counters are cumulative, so features are increments per
time_step, log1p. Readouts are irregular workshop/remote snapshots, not
1 Hz OBD. Sequences with >=15 readouts kept: 4,313 vehicles (124 fault).
Healthy class-0 vehicles split by vehicle: train 300 / validation 500 /
test 500. Detection trained on healthy train only; monitored = 12
increment features selected on healthy train only. Rolling 8-readout
windows. Thresholds from healthy validation windows only; full tradeoff
curve below, no threshold chosen on fault data.

### Tradeoff curve (vehicle alarm rate: any window alarms)

| Healthy-val percentile | Riemann healthy FA | Riemann all-fault | Riemann class 4 (6-0) | RMS healthy FA | RMS all-fault | RMS class 4 |
|---|---|---|---|---|---|---|
| 90 | 0.254 | 0.202 | 0.261 | 0.412 | 0.307 | 0.348 |
| 95 | 0.154 | 0.113 | 0.159 | 0.244 | 0.186 | 0.217 |
| 97.5 | 0.092 | 0.065 | 0.087 | 0.158 | 0.113 | 0.116 |
| 99 | 0.030 | 0.040 | 0.044 | 0.092 | 0.065 | 0.058 |
| 99.5 | 0.014 | 0.008 | 0.000 | 0.044 | 0.057 | 0.044 |

Final-window alarm rate at the 95th percentile: Riemann fault 0.073 vs
healthy 0.060; RMS fault 0.065 vs healthy 0.078. Class 2 (24-12 before
failure) never alarms under Riemann at any threshold. First-alarm lead
times are not meaningful here: alarms fire throughout healthy sequences
too, so a median lead of ~48 time_step before the last readout at the 95th
percentile is mostly false-alarm timing, not early detection.

### Isolation (time-to-failure bin, supervised centroids, 63 tested)

Riemann 0.302, RMS 0.206. Both are below the majority-class rate
(always predict class 4: 0.556), so neither isolates usefully; Riemann is
less bad.

### Verdict

On real on-road gradual degradation, neither method detects: at every
threshold, fault vehicles alarm at about the healthy false-alarm rate.
Riemann's one real edge is false-alarm discipline — at matched healthy
validation percentiles its healthy vehicle false-alarm rate is roughly
40% lower than RMS (0.154 vs 0.244 at 95th; 0.030 vs 0.092 at 99th) —
but it buys that with equal-or-lower fault detection, so it is a quieter
detector, not a better one. Threshold tuning on healthy validation cuts
false alarms exactly as expected and detection falls with them; there is
no operating point on this curve worth deploying.

Updated honest claim: regime conditioning fixed steady-offset blindness
in lab data; on anonymised on-road counter readouts with usage-intensity
regime only, Riemann does not detect imminent Component X failure above
chance. Named next steps, in order: identified RPM/load regime channels
(not available in this anonymised set), histogram-shape features instead
of raw increments, and per-vehicle baseline normalisation. Until then,
no car-diagnostics claim.

Reproduce: `python3 run_onroad.py` (downloads SCANIA validation files,
CC BY 4.0; needs NumPy and the reservoir port as above).
Raw output: `results_onroad.json`.

## Per-vehicle baselines + histogram/Wasserstein, SCANIA, 2026-12-21

Grok's named next steps, implemented as specified: per-vehicle baselines
(each vehicle's early segment as its own distribution), histogram-shape /
Wasserstein features, gap-tolerant windows for the irregular snapshots.
Same usable vehicles, same healthy split by vehicle (seed 20261221,
train 300 / val 500 / test 500), thresholds from healthy validation
windows only. Previous Riemann (regime-conditioned) and RMS recomputed
on the identical evaluation windows as baselines, so their numbers move
slightly from the section above.

Method details: baseline = first max(6, min(20, n//3)) increments of the
vehicle's own sequence (assumption: early segment healthier than the
end, whose readout is labelled by time-to-failure). Windows are
gap-tolerant: post-baseline increments within the trailing 35 time_step
(median span of 8 readouts), 4-12 increments, no forced regular grid.
Methods: `pv_riemann` = regime-conditioned residuals divided by the
vehicle's own baseline median |residual| per channel (floored at 0.5x
fleet scale); `pv_wasserstein_channels` = per monitored channel,
Wasserstein-1 between baseline and window increment-rate distributions;
`pv_wasserstein_histograms` = the 6 true histogram variable groups
(10/10/10/11/20/36 bins), W1 over bin index between baseline and window
counter-increment distributions; `pv_mean_shift` = non-Wasserstein
per-vehicle control, |window mean - baseline mean| / baseline sd.
Channel scales from healthy-train windows only.

### Tradeoff (vehicle alarm rate: any window alarms; healthy / all-fault / class 4)

| Healthy-val pct | RMS | Riemann prev | PV Riemann | PV W1 channels | PV W1 histograms | PV mean-shift |
|---|---|---|---|---|---|---|
| 90 | .360/.307/.290 | .240/.177/.217 | .286/.226/.188 | .312/.282/.290 | .226/.218/.232 | .378/.347/.333 |
| 95 | .232/.177/.174 | .134/.089/.130 | .160/.105/.101 | .196/.177/.174 | .148/.121/.101 | .186/.169/.159 |
| 97.5 | .142/.073/.043 | .070/.057/.072 | .068/.073/.087 | .116/.137/.145 | .104/.065/.058 | .114/.089/.087 |
| 99 | .070/.057/.029 | .034/.040/.043 | .032/.016/.029 | .056/.048/.043 | .044/.040/.029 | .058/.048/.058 |
| 99.5 | .040/.032/.014 | .016/.008/.000 | .024/.016/.029 | .030/.032/.029 | .040/.040/.029 | .036/.040/.058 |

Final-window alarm at 95th: healthy vs all-fault — RMS .078/.057,
Riemann prev .052/.048, PV Riemann .054/.057, PV W1 channels .084/.089,
PV W1 histograms .092/.057, PV mean-shift .098/.097. Median final-window
score, healthy test vs class 4: every method scores class 4 at or below
healthy except PV W1 histograms (.812 vs .820, a hair above).

### Isolation (time-to-failure bin, 63 tested, majority class 0.556)

RMS 0.238, Riemann prev 0.317, PV Riemann 0.270, PV W1 channels 0.302,
PV W1 histograms 0.270, PV mean-shift 0.317. All below majority-class;
none isolates usefully.

### Verdict

Per-vehicle baselines and Wasserstein features do not rescue detection
on this data. The single cell where fault alarms exceed healthy false
alarms by a visible margin — PV W1 channels at the 97.5th percentile,
0.137 vs 0.116 (class 4: 0.145) — does not hold at 95th (0.177 vs
0.196), its median class-4 final score sits below healthy, and with 124
fault vehicles the gap is a handful of trucks: noise, not separation.
PV Riemann is worse than fleet-scaled Riemann at 95th (fault 0.105 vs
0.089 at higher false alarms 0.160 vs 0.134) — per-vehicle residual
normalisation amplifies quiet vehicles' noise. Histogram-shape W1 is
the only score whose class-4 median exceeds healthy at all, and by
0.008; its alarm rates stay below the false-alarm floor. The simple
mean-shift control matches or beats the Wasserstein variants, so the
distribution-shape machinery buys nothing here over a per-vehicle mean.

Honest claim, updated: on anonymised SCANIA counter readouts, neither
fleet nor per-vehicle baselines, neither scalar thresholds nor
Wasserstein distribution distances, separate imminent Component X
failure from healthy fleet variance. What remains untested is what this
dataset cannot provide: identified RPM/load channels, true 1 Hz
on-road signals (vibration/temperature/current), and longer per-vehicle
healthy baselines than a median 34-readout trace allows. No
car-diagnostics claim.

Reproduce: `python3 run_pervehicle.py`. Raw output:
`results_pervehicle.json`.
