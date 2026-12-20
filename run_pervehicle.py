#!/usr/bin/env python3
"""Per-vehicle baseline + histogram/Wasserstein test: SCANIA Component X.

Follow-up to run_onroad.py (neither Riemann nor RMS detected above the
healthy false-alarm rate). Implements the named next steps: per-vehicle
baselines (each vehicle's early segment as its own distribution),
histogram-shape / Wasserstein features, gap-tolerant windows for the
irregular snapshots.

Same protocol as run_onroad.py: same usable vehicles (>=15 readouts),
same healthy split by vehicle (seed 20261221, train 300 / val 500 /
test 500), detection trained on healthy train only, thresholds from
healthy validation windows only, tradeoff curve at matched percentiles.
Previous Riemann (regime-conditioned) and RMS are recomputed on the
identical evaluation windows as baselines, so numbers differ slightly
from run_onroad.py (windows here are post-baseline, gap-tolerant).

Per-vehicle baseline: first max(6, min(20, n//3)) increments of the
vehicle's own sequence. Assumption, stated plainly: the early segment
is healthier than the end (last readout is labelled by time-to-failure).
For healthy vehicles it is just an early reference distribution.

Gap-tolerant windows: window ending at increment i = post-baseline
increments within the trailing 35 time_step (median span of 8 readouts
in this data), at most the 12 most recent, at least the 4 most recent
regardless of gap. No forced regular grid.

Methods:
- rms_prev: window RMS of healthy-standardised monitored channels.
- riemann_prev: regime-conditioned exogenous-reservoir residuals,
  fleet residual scale (as run_onroad.py).
- pv_riemann: same residuals divided by the vehicle's own baseline
  median |residual| per channel (floored at 0.5x fleet scale).
- pv_wasserstein_channels: per monitored channel, 1-D Wasserstein-1
  (quantile-grid approximation) between baseline increment-rate
  distribution and window distribution.
- pv_wasserstein_histograms: the 6 true histogram variable groups
  (167/158/272: 10 bins, 291: 11, 459: 20, 397: 36); distribution =
  counter increments summed over segment, normalised; W1 over bin index
  between baseline and window distributions.
- pv_mean_shift (control): |window mean - baseline mean| / baseline sd
  per monitored channel. Non-Wasserstein per-vehicle control.

W1/mean-shift channel scales: median raw value over healthy-train
windows (healthy only). Scores: mean log1p(raw/scale), as before.
Isolation: final-window profile vectors, supervised centroids from half
the fault vehicles (same split for every method), tested on the rest.
"""
import json, os, sys, urllib.request
from collections import defaultdict
import numpy as np

BASE = "https://scania.open.care.snd.se/downloads/public/2024-34/3/data/"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "scania")
WIN_SPAN = 35.0     # trailing time_step span (median 8-readout span)
WIN_MIN, WIN_MAX = 4, 12
WASH = 5
sys.path.insert(0, os.path.expanduser("~/workspace/riemann-ctt-api"))
from reservoir import Reservoir, RidgeReadout  # noqa: E402

METHODS = ["rms_prev", "riemann_prev", "pv_riemann",
           "pv_wasserstein_channels", "pv_wasserstein_histograms",
           "pv_mean_shift"]


def download(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        os.makedirs(DATA, exist_ok=True)
        urllib.request.urlretrieve(BASE + name, p)
    return p


def w1_samples(a, b, grid=np.linspace(0.02, 0.98, 25)):
    """Approx 1-D Wasserstein-1 between two samples via quantile grid."""
    return float(np.mean(np.abs(np.quantile(a, grid) - np.quantile(b, grid))))


def w1_hist(p, q):
    """Exact W1 over unit-spaced bin index for two distributions."""
    return float(np.sum(np.abs(np.cumsum(p) - np.cumsum(q))[:-1]))


def main():
    rng = np.random.default_rng(20261221)
    lab = np.genfromtxt(download("validation_labels.csv"), delimiter=",",
                        skip_header=1, dtype=int)
    labels = dict(zip(lab[:, 0], lab[:, 1]))
    p = download("validation_operational_readouts.csv")
    hdr = open(p).readline().strip().split(",")
    d = np.genfromtxt(p, delimiter=",", skip_header=1)
    vid, t, X = d[:, 0].astype(int), d[:, 1], d[:, 2:]
    o = np.lexsort((t, vid)); vid, t, X = vid[o], t[o], X[o]
    starts = np.flatnonzero(np.r_[True, vid[1:] != vid[:-1]])
    bounds = list(starts) + [len(vid)]
    spans = {int(vid[a]): (a, b) for a, b in zip(bounds[:-1], bounds[1:])
             if b - a >= 15}
    healthy = [v for v in spans if labels.get(v, 0) == 0]
    fault = {c: [v for v in spans if labels.get(v) == c] for c in (1, 2, 3, 4)}
    rng.shuffle(healthy)
    h_train, h_val, h_test = healthy[:300], healthy[300:800], healthy[800:1300]
    needed = h_train + h_val + h_test + [v for c in (1, 2, 3, 4) for v in fault[c]]
    print(f"usable {len(spans)} healthy {len(healthy)} "
          f"fault {[len(fault[c]) for c in fault]} needed {len(needed)}",
          flush=True)

    # histogram groups: variable prefix with >1 bin column
    groups = defaultdict(list)
    for j, h in enumerate(hdr[2:]):
        groups[h.rsplit("_", 1)[0]].append(j)
    hist_groups = {g: idx for g, idx in sorted(groups.items()) if len(idx) > 1}
    print("histogram groups", {g: len(i) for g, i in hist_groups.items()},
          flush=True)

    seqs = {}
    for v in needed:
        a, b = spans[v]
        dt = np.diff(t[a:b])
        dx = np.diff(X[a:b], axis=0)
        dx = np.where(np.isnan(dx), 0.0, np.maximum(dx, 0.0))
        n = len(dt)
        base_n = int(max(6, min(20, n // 3)))
        seqs[v] = {"t": t[a + 1:b], "dt": np.log(dt),
                   "total": np.log1p(dx.sum(1) / dt),
                   "rate": np.log1p(dx / dt[:, None]), "dx": dx,
                   "base_n": base_n}

    # monitored feature selection + standardisation, healthy train only
    R = np.vstack([seqs[v]["rate"] for v in h_train])
    zero_frac = (R == 0).mean(0)
    iqr = np.percentile(R, 75, axis=0) - np.percentile(R, 25, axis=0)
    cand = np.flatnonzero(zero_frac < 0.2)
    mon = cand[np.argsort(-iqr[cand])[:12]]
    mu, sd = R[:, mon].mean(0), R[:, mon].std(0) + 1e-9
    reg_mu = np.array([np.mean([seqs[v]["dt"].mean() for v in h_train]),
                       np.mean([seqs[v]["total"].mean() for v in h_train])])
    reg_sd = np.array([np.std(np.concatenate([seqs[v]["dt"] for v in h_train])),
                       np.std(np.concatenate([seqs[v]["total"] for v in h_train]))]) + 1e-9
    print("monitored", [hdr[2 + i] for i in mon], flush=True)

    def monitored(v):
        return (seqs[v]["rate"][:, mon] - mu) / sd

    # exogenous reservoir readouts, healthy train only (as run_onroad.py)
    res = [Reservoir(seed=0), Reservoir(seed=1)]

    def feats(v):
        s = seqs[v]
        g = np.column_stack([(s["dt"] - reg_mu[0]) / reg_sd[0],
                             (s["total"] - reg_mu[1]) / reg_sd[1]])
        return np.hstack([res[0].run(g[:, 0], washout=0),
                          res[1].run(g[:, 1], washout=0)])

    F = np.vstack([feats(v)[WASH:] for v in h_train])
    T = np.vstack([monitored(v)[WASH:] for v in h_train])
    readouts, scale = [], []
    for j in range(len(mon)):
        ro = RidgeReadout().fit(F, T[:, j])
        scale.append(np.sqrt(np.mean((T[:, j] - ro.predict(F)) ** 2)))
        readouts.append(ro)
    scale = np.array(scale)
    print("fleet residual scale", scale.round(3), flush=True)

    def windows(v):
        """Gap-tolerant post-baseline windows: list of index arrays."""
        s = seqs[v]
        tt, bn, n = s["t"], s["base_n"], len(s["t"])
        out = []
        for i in range(bn + WIN_MIN - 1, n):
            idx = [k for k in range(bn, i + 1) if tt[k] > tt[i] - WIN_SPAN]
            if len(idx) < WIN_MIN:
                idx = list(range(i - WIN_MIN + 1, i + 1))
            out.append(np.array(idx[-WIN_MAX:]))
        return out

    def raw_profiles(v):
        """Per-window raw vectors for every method (pre-scaling)."""
        s = seqs[v]
        bn = s["base_n"]
        wins = windows(v)
        mon_v = monitored(v)
        f = feats(v)
        pred = np.column_stack([ro.predict(f) for ro in readouts])
        resid = np.abs(mon_v - pred)                      # per increment
        base_resid = np.median(resid[WASH:bn], axis=0) if bn > WASH \
            else np.median(resid[:bn], axis=0)
        pv_scale = np.maximum(base_resid, 0.5 * scale)
        base_rate = s["rate"][:bn][:, mon]
        base_mean, base_sd = base_rate.mean(0), base_rate.std(0) + 1e-9
        base_hist = {}
        for g, idx in hist_groups.items():
            tot = s["dx"][:bn][:, idx].sum(0)
            base_hist[g] = tot / tot.sum() if tot.sum() > 0 else None
        raw = {m: [] for m in METHODS}
        for w in wins:
            raw["rms_prev"].append(
                np.sqrt(np.mean(mon_v[w] ** 2, axis=0)))
            raw["riemann_prev"].append(
                np.sqrt(np.mean((resid[w] / scale) ** 2, axis=0)))
            raw["pv_riemann"].append(
                np.sqrt(np.mean((resid[w] / pv_scale) ** 2, axis=0)))
            raw["pv_wasserstein_channels"].append(np.array([
                w1_samples(base_rate[:, j], s["rate"][w][:, mon[j]])
                for j in range(len(mon))]))
            hg = []
            for g, idx in hist_groups.items():
                tot = s["dx"][w][:, idx].sum(0)
                if base_hist[g] is None or tot.sum() <= 0:
                    hg.append(0.0)
                else:
                    hg.append(w1_hist(base_hist[g], tot / tot.sum()))
            raw["pv_wasserstein_histograms"].append(np.array(hg))
            raw["pv_mean_shift"].append(
                np.abs(s["rate"][w][:, mon].mean(0) - base_mean) / base_sd)
        return {m: np.array(raw[m]) for m in METHODS}

    cache = {v: raw_profiles(v) for v in needed}
    print("profiles done", flush=True)

    # channel scales from healthy-train windows only
    chan_scale = {}
    for m in METHODS:
        allw = np.vstack([cache[v][m] for v in h_train])
        chan_scale[m] = np.median(allw, axis=0) + 1e-9

    def scores(v, m):
        return np.mean(np.log1p(cache[v][m] / chan_scale[m]), axis=1)

    pcts = [90, 95, 97.5, 99, 99.5]
    thr = {m: {str(q): float(np.percentile(
        np.concatenate([scores(v, m) for v in h_val]), q)) for q in pcts}
        for m in METHODS}

    def eval_group(vehicles, m, q):
        th = thr[m][str(q)]
        veh, fin, win = [], [], []
        for v in vehicles:
            a = scores(v, m) > th
            veh.append(a.any()); fin.append(a[-1]); win.append(a.mean())
        return {"vehicle_alarm_rate": round(float(np.mean(veh)), 4),
                "final_window_alarm_rate": round(float(np.mean(fin)), 4),
                "window_alarm_rate": round(float(np.mean(win)), 4),
                "vehicles": len(vehicles)}

    tradeoff = {}
    for q in pcts:
        tradeoff[str(q)] = {}
        for m in METHODS:
            tradeoff[str(q)][m] = {
                "healthy_test": eval_group(h_test, m, q),
                **{f"class_{c}": eval_group(fault[c], m, q)
                   for c in (1, 2, 3, 4)},
                "all_fault": eval_group(
                    [v for c in (1, 2, 3, 4) for v in fault[c]], m, q)}
        print(q, {m: (tradeoff[str(q)][m]["healthy_test"]["vehicle_alarm_rate"],
                      tradeoff[str(q)][m]["all_fault"]["vehicle_alarm_rate"],
                      tradeoff[str(q)][m]["class_4"]["vehicle_alarm_rate"])
                  for m in METHODS}, flush=True)

    # median final-window scores, healthy test vs class 4 (separation check)
    medians = {m: {"healthy_test": round(float(np.median(
                    [scores(v, m)[-1] for v in h_test])), 4),
                   "class_4": round(float(np.median(
                    [scores(v, m)[-1] for v in fault[4]])), 4)}
               for m in METHODS}

    # isolation: final-window profiles, one fixed half/half split
    split = {}
    for c in (1, 2, 3, 4):
        vs = fault[c][:]
        rng.shuffle(vs)
        half = max(1, len(vs) // 2)
        split[c] = (vs[:half], vs[half:])
    isolation = {}
    for m in METHODS:
        cent = {c: np.mean([np.log1p(cache[v][m][-1] / chan_scale[m])
                            for v in split[c][0]], axis=0)
                for c in (1, 2, 3, 4)}
        ok = tot = 0
        per = {}
        for c in (1, 2, 3, 4):
            good = 0
            for v in split[c][1]:
                prof = np.log1p(cache[v][m][-1] / chan_scale[m])
                pred = min(cent, key=lambda k: np.linalg.norm(prof - cent[k]))
                good += pred == c
            per[f"class_{c}"] = round(good / max(1, len(split[c][1])), 3)
            ok += good; tot += len(split[c][1])
        isolation[m] = {**per, "overall": round(ok / tot, 3), "tested": tot}
    print(json.dumps(isolation, indent=2), flush=True)
    print("medians", json.dumps(medians), flush=True)

    out = {"dataset": "SCANIA Component X validation segment, CC BY 4.0, "
                      "doi:10.5878/bnh5-ka77",
           "usable_vehicles": len(spans),
           "healthy_split": {"train": len(h_train), "val": len(h_val),
                             "test": len(h_test)},
           "fault_vehicles": {str(c): len(fault[c]) for c in fault},
           "monitored_features": [hdr[2 + i] for i in mon],
           "histogram_groups": {g: len(i) for g, i in hist_groups.items()},
           "baseline": "first max(6,min(20,n//3)) increments per vehicle",
           "window": f"gap-tolerant trailing {WIN_SPAN} time_step, "
                     f"{WIN_MIN}-{WIN_MAX} post-baseline increments",
           "thresholds_healthy_val_percentile": thr,
           "tradeoff": tradeoff,
           "median_final_window_score": medians,
           "isolation_tte_bin": isolation}
    with open(os.path.join(HERE, "results_pervehicle.json"), "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
