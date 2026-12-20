#!/usr/bin/env python3
"""Riemann-CTT Reservoir vs plain RMS on EngineFaultDB (public, GPL-3.0).

Protocol (promised publicly 2026-12-21):
- Public labelled-fault vehicle dataset, downloaded by this script.
- Detection trained on healthy data only (label 0, first half).
- Detection and isolation reported separately.
- No cherry-picking: fixed windows/offsets, all faults, results as measured.

Dataset caveat: EngineFaultDB has no timestamps and no fault-onset markers,
so detection delay is measured in samples on spliced healthy->fault
sequences, not seconds, and there is no true pre-fault lead time to measure.
"""
import json, os, sys, urllib.request
import numpy as np

DATA_URL = ("https://raw.githubusercontent.com/leoxthomas/EngineFaultDB/"
            "main/EngineFaultDB_Final.csv")
HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "data", "EngineFaultDB_Final.csv")
# OBD-II-obtainable channels: MAP, TPS, RPM, Speed, CO, HC, O2, Lambda
# (indices into the 14 feature columns; dyno Force/Power/consumption excluded)
CHANNELS = [0, 4, 8, 12]
CH_NAMES = ["MAP", "RPM", "CO", "Lambda"]
LABELS = {0: "no fault", 1: "rich mixture", 2: "lean mixture", 3: "low voltage"}
WIN = 120          # window length (samples)
N_WIN = 25         # windows per class for detection/isolation test
sys.path.insert(0, os.path.expanduser("~/workspace/riemann-ctt-api"))
from reservoir import Reservoir, RidgeReadout  # noqa: E402


def load():
    if not os.path.exists(CSV):
        os.makedirs(os.path.dirname(CSV), exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, CSV)
    d = np.loadtxt(CSV, delimiter=",", skiprows=1)
    y = d[:, 0].astype(int)
    X = d[:, 1:][:, CHANNELS].copy()
    Xfull = d[:, 1:].copy()  # all 14 feature columns, for regime channels
    return X, Xfull, y


def windows(block, n=N_WIN, win=WIN):
    """n evenly spaced non-overlapping-ish windows from a class block."""
    starts = np.linspace(0, len(block) - win, n).astype(int)
    return [block[s:s + win] for s in starts]


def main():
    X, Xfull, y = load()
    blocks = {c: X[y == c] for c in range(4)}
    healthy = blocks[0]
    h_train, h_rest = healthy[:8000], healthy[8000:]
    h_val, h_test = h_rest[:4000], h_rest[4000:]
    mu, sd = h_train.mean(0), h_train.std(0) + 1e-9
    Z = {c: (b - mu) / sd for c, b in blocks.items()}
    z_train = (h_train - mu) / sd
    z_val = (h_val - mu) / sd
    z_test_h = (h_test - mu) / sd

    # --- Riemann: per-channel one-step readout trained on healthy only ---
    readouts, resid_scale = [], []
    for ch in range(len(CHANNELS)):
        F, T = [], []
        for seg in range(4):
            series = z_train[seg * 2000:seg * 2000 + 1500, ch]
            feats = Reservoir(seed=0).run(series, washout=100)
            F.append(feats[:-1]); T.append(series[101:])
        F = np.vstack(F); T = np.concatenate(T)
        ro = RidgeReadout().fit(F, T)
        pred = ro.predict(F)
        resid_scale.append(np.sqrt(np.mean((T - pred) ** 2)))
        readouts.append(ro)
    resid_scale = np.array(resid_scale)

    def riemann_profile(win_z):
        """Per-channel residual RMSE / healthy residual scale."""
        prof = []
        for ch in range(len(CHANNELS)):
            s = win_z[:, ch]
            feats = Reservoir(seed=0).run(s, washout=50)
            pred = readouts[ch].predict(feats[:-1])
            rmse = np.sqrt(np.mean((s[51:] - pred) ** 2))
            prof.append(rmse / resid_scale[ch])
        return np.array(prof)

    def rms_profile(win_z):
        return np.sqrt(np.mean(win_z ** 2, axis=0))

    def score(prof):
        return float(np.mean(np.log1p(prof)))

    # --- Regime-conditioned variants (follow-up, 2026-12-21) ---
    # Regime channels: RPM (feature 4) and TPS/load (feature 1).
    # Monitored channels: MAP (0), CO (8), Lambda (12). RPM moves from
    # monitored to regime input; everything else (splits, windows,
    # threshold rule, RMS baseline) is unchanged.
    blocks_full = {c: Xfull[y == c] for c in range(4)}
    healthy_full = blocks_full[0]
    mu_f, sd_f = healthy_full[:8000].mean(0), healthy_full[:8000].std(0) + 1e-9
    ZF = {c: (b - mu_f) / sd_f for c, b in blocks_full.items()}
    zf_train = ZF[0][:8000]
    zf_val = ZF[0][8000:12000]
    zf_test_h = ZF[0][12000:]
    REG = [4, 1]        # RPM, TPS
    MON = [0, 8, 12]    # MAP, CO, Lambda
    MON_NAMES = ["MAP", "CO", "Lambda"]

    # Variant A: exogenous-regime reservoir. Reservoirs are driven by the
    # regime channels (RPM seed 0, TPS seed 1); ridge readouts trained on
    # healthy segments predict each monitored channel contemporaneously.
    # Residual = actual - regime-expected value, so a steady fault offset
    # that the regime does not explain stays in the residual.
    exo_readouts, exo_scale = [], []
    for ch in MON:
        F, T = [], []
        for seg in range(4):
            s_ = zf_train[seg * 2000:seg * 2000 + 1500]
            f1 = Reservoir(seed=0).run(s_[:, REG[0]], washout=100)
            f2 = Reservoir(seed=1).run(s_[:, REG[1]], washout=100)
            F.append(np.hstack([f1, f2])); T.append(s_[100:, ch])
        F = np.vstack(F); T = np.concatenate(T)
        ro = RidgeReadout().fit(F, T)
        exo_scale.append(np.sqrt(np.mean((T - ro.predict(F)) ** 2)))
        exo_readouts.append(ro)
    exo_scale = np.array(exo_scale)

    def exo_profile(win_full_z):
        f1 = Reservoir(seed=0).run(win_full_z[:, REG[0]], washout=50)
        f2 = Reservoir(seed=1).run(win_full_z[:, REG[1]], washout=50)
        F = np.hstack([f1, f2])
        prof = []
        for i, ch in enumerate(MON):
            pred = exo_readouts[i].predict(F)
            rmse = np.sqrt(np.mean((win_full_z[50:, ch] - pred) ** 2))
            prof.append(rmse / exo_scale[i])
        return np.array(prof)

    # Variant B (non-reservoir control): per-regime-bin residual statistics.
    # 3x3 RPM x TPS bins from healthy-train quantiles; residual = actual -
    # healthy conditional mean in bin, scaled by healthy within-bin RMS.
    NB = 3
    edges = [np.quantile(zf_train[:, c], np.linspace(0, 1, NB + 1)[1:-1])
             for c in REG]
    def bin_id(a):
        return (np.digitize(a[:, REG[0]], edges[0]) * NB
                + np.digitize(a[:, REG[1]], edges[1]))
    b_train = bin_id(zf_train)
    cond_mean = np.zeros((NB * NB, len(MON)))
    cond_rms = np.ones((NB * NB, len(MON)))
    g_mean = zf_train[:, MON].mean(0)
    g_rms = np.sqrt(np.mean((zf_train[:, MON] - g_mean) ** 2, axis=0))
    bin_counts = []
    for b in range(NB * NB):
        m = b_train == b
        bin_counts.append(int(m.sum()))
        if m.sum() >= 30:
            cond_mean[b] = zf_train[m][:, MON].mean(0)
            cond_rms[b] = np.sqrt(np.mean(
                (zf_train[m][:, MON] - cond_mean[b]) ** 2, axis=0))
        else:  # sparse bin: fall back to global healthy statistics
            cond_mean[b] = g_mean
            cond_rms[b] = g_rms

    def bin_profile(win_full_z):
        b = bin_id(win_full_z)
        r = (win_full_z[:, MON] - cond_mean[b]) / cond_rms[b]
        return np.sqrt(np.mean(r ** 2, axis=0))

    # Conditioned methods need full-channel windows; map class -> windows
    test_wins_full = {0: windows(zf_test_h)}
    for c in (1, 2, 3):
        test_wins_full[c] = windows(ZF[c][len(ZF[c]) // 2:])
    cent_wins_full = {c: windows(ZF[c][:len(ZF[c]) // 2], n=20)
                      for c in (1, 2, 3)}
    val_wins_full = windows(zf_val)

    # --- thresholds from healthy validation windows (95th percentile) ---
    val_wins = windows(z_val)
    test_wins = {0: windows(z_test_h)}
    for c in (1, 2, 3):
        test_wins[c] = windows(Z[c][len(Z[c]) // 2:])
    # name -> (profile fn, uses full-channel windows)
    METHODS = [("riemann", riemann_profile, False),
               ("rms", rms_profile, False),
               ("riemann_regime_conditioned", exo_profile, True),
               ("regime_bin_control", bin_profile, True)]
    thr = {}
    for name, fn, full in METHODS:
        vw = val_wins_full if full else val_wins
        thr[name] = float(np.percentile([score(fn(w)) for w in vw], 95))

    # --- detection: healthy test + each fault (second half of fault blocks
    #     for test; first half reserved for isolation centroids) ---
    profiles = {name: {} for name, _, _ in METHODS}
    for name, fn, full in METHODS:
        tw = test_wins_full if full else test_wins
        for c in range(4):
            profiles[name][c] = [fn(w) for w in tw[c]]

    detection = {}
    for name, _, _ in METHODS:
        detection[name] = {}
        for c in range(4):
            scores = [score(p) for p in profiles[name][c]]
            alarms = [s > thr[name] for s in scores]
            episodes = sum(1 for i, a in enumerate(alarms)
                           if a and (i == 0 or not alarms[i - 1]))
            detection[name][LABELS[c]] = {
                "alarm_rate": round(float(np.mean(alarms)), 3),
                "episodes": episodes, "windows": len(alarms),
                "median_score": round(float(np.median(scores)), 3)}

    # --- detection delay: spliced healthy->fault, sliding score ---
    delays = {name: {} for name, _, _ in METHODS}
    for name, fn, full in METHODS:
        for c in (1, 2, 3):
            ds = []
            for t in range(6):
                if full:
                    h_seg = zf_test_h[t * 350:t * 350 + 200]
                    f_seg = ZF[c][len(ZF[c]) // 2 + t * 600:
                                  len(ZF[c]) // 2 + t * 600 + 400]
                else:
                    h_seg = z_test_h[t * 350:t * 350 + 200]
                    f_seg = Z[c][len(Z[c]) // 2 + t * 600:
                                 len(Z[c]) // 2 + t * 600 + 400]
                seq = np.vstack([h_seg, f_seg])
                delay = None
                for end in range(200, len(seq), 50):
                    w = seq[end - WIN:end]
                    if score(fn(w)) > thr[name]:
                        delay = end - 200
                        break
                ds.append(delay)
            delays[name][LABELS[c]] = {
                "median_delay_samples": (None if all(d is None for d in ds)
                                         else float(np.median(
                                             [d for d in ds if d is not None]))),
                "detected_of_6": sum(d is not None for d in ds),
                "delays": ds}

    # --- isolation: nearest centroid of channel profile (supervised
    #     centroids from first half of each fault block) ---
    isolation = {}
    for name, fn, full in METHODS:
        centroids = {}
        for c in (1, 2, 3):
            cw = (cent_wins_full[c] if full
                  else windows(Z[c][:len(Z[c]) // 2], n=20))
            centroids[c] = np.mean([np.log1p(fn(w)) for w in cw], axis=0)
        isolation[name] = {}
        correct = total = 0
        for c in (1, 2, 3):
            ok = 0
            for p in profiles[name][c]:
                pred = min(centroids,
                           key=lambda k: np.linalg.norm(np.log1p(p) - centroids[k]))
                ok += pred == c
            isolation[name][LABELS[c]] = round(ok / len(profiles[name][c]), 3)
            correct += ok
            total += len(profiles[name][c])
        isolation[name]["overall"] = round(correct / total, 3)

    out = {"thresholds_95pct_healthy_val": thr, "detection": detection,
           "detection_delay_spliced": delays, "isolation": isolation,
           "healthy_residual_scale": dict(zip(CH_NAMES,
                                              resid_scale.round(3))),
           "regime_conditioned": {
               "regime_channels": ["RPM", "TPS"],
               "monitored_channels": MON_NAMES,
               "exo_healthy_residual_scale": dict(
                   zip(MON_NAMES, exo_scale.round(4))),
               "regime_bin_counts_healthy_train": bin_counts}}
    print(json.dumps(out, indent=2))
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
