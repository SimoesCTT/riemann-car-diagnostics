# Riemann car diagnostics test

Riemann-CTT Reservoir (v0.8.1 Single) vs plain RMS threshold on the public
EngineFaultDB labelled engine-fault dataset. Detection trained on healthy
data only; detection and isolation reported separately.

**Result: Riemann mostly lost unconditioned; regime-conditioned residuals
(RPM/TPS) tie RMS on rich mixture and detect the steady-offset faults RMS
misses, at a false-alarm cost, isolation still behind RMS. On-road
follow-up (SCANIA Component X, real fleet gradual degradation): neither
Riemann nor RMS detects above the healthy false-alarm rate at any
threshold; Riemann is quieter, not better. Per-vehicle baselines + histogram/Wasserstein follow-up: still no separation from healthy fleet variance; the simple per-vehicle mean-shift control matches the Wasserstein variants.** See
[RESULTS.md](RESULTS.md) for the full numbers and verdict. Published as
promised, win or lose.

Run: `python3 run_test.py` — downloads EngineFaultDB (GPL-3.0) from
https://github.com/leoxthomas/EngineFaultDB ; needs NumPy and the reservoir
port from https://github.com/SimoesCTT/riemann-ctt-api at
`~/workspace/riemann-ctt-api` (adjust the path in the script).

Free demo API: https://riemann-ctt-api.onrender.com
Research licence: https://payhip.com/b/6zHrs

On-road test: `python3 run_onroad.py` — downloads SCANIA Component X
validation files (CC BY 4.0, DOI 10.5878/bnh5-ka77).
Per-vehicle/Wasserstein follow-up: `python3 run_pervehicle.py`.
