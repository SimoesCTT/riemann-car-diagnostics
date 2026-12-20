#!/usr/bin/env python3
"""On-road gradual-degradation test: SCANIA Component X (CC BY 4.0).

Real fleet data: anonymised engine component, operational counter/histogram
readouts over each truck's life, repair labels. Validation segment used:
5,046 vehicles, last readout randomly placed; class_label = time-to-failure
window at last readout (0: >48 or no failure in window, 1: 48-24,
2: 24-12, 3: 12-6, 4: 6-0 time_step before failure).

Protocol: healthy (class 0) vehicles split by vehicle into train/val/test.
Detection trained on healthy train only. Thresholds from healthy validation
windows only, tradeoff curve reported. Fault vehicles (classes 1-4) are
never trained on for detection. Isolation (time-to-failure bin) uses
supervised centroids from half the fault vehicles, tested on the other half.

Features: counters are cumulative, so increments per time_step, log1p.
Regime channels (exogenous reservoir drive): log dt and total counter
increment rate (usage intensity; variable names are anonymised, so no
RPM/load channel can be identified - stated plainly in RESULTS.md).
Monitored: 12 increment features selected on healthy train only
(zero-fraction < 0.2, largest IQR). RMS baseline on same monitored features.
"""
import json, os, sys, urllib.request
import numpy as np

BASE = "https://scania.open.care.snd.se/downloads/public/2024-34/3/data/"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "scania")
WIN = 8
WASH = 5
sys.path.insert(0, os.path.expanduser("~/workspace/riemann-ctt-api"))
from reservoir import Reservoir, RidgeReadout  # noqa: E402


def download(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        os.makedirs(DATA, exist_ok=True)
        urllib.request.urlretrieve(BASE + name, p)
    return p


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
    # per-vehicle increment sequences
    seqs = {}
    starts = np.flatnonzero(np.r_[True, vid[1:] != vid[:-1]])
    bounds = list(starts) + [len(vid)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < WIN + WASH + 2:
            continue
        dt = np.diff(t[a:b]); dt = np.where(dt <= 0, np.nanmedian(dt[dt > 0]), dt)
        dx = np.diff(X[a:b], axis=0)
        dx = np.where(np.isnan(dx), 0.0, np.maximum(dx, 0.0))
        rate = np.log1p(dx / dt[:, None])
        total = np.log1p(dx.sum(1) / dt)
        seqs[int(vid[a])] = {"t": t[a + 1:b], "dt": np.log(dt),
                             "total": total, "rate": rate}
    healthy = [v for v in seqs if labels.get(v, 0) == 0]
    fault = {c: [v for v in seqs if labels.get(v) == c] for c in (1, 2, 3, 4)}
    rng.shuffle(healthy)
    h_train, h_val, h_test = healthy[:300], healthy[300:800], healthy[800:1300]
    print(f"usable vehicles {len(seqs)} healthy {len(healthy)} "
          f"fault {[len(fault[c]) for c in fault]}", flush=True)

    # feature selection + standardisation on healthy train only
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

    def regime(v):
        s = seqs[v]
        return np.column_stack([(s["dt"] - reg_mu[0]) / reg_sd[0],
                                (s["total"] - reg_mu[1]) / reg_sd[1]])

    def monitored(v):
        return (seqs[v]["rate"][:, mon] - mu) / sd

    # train exogenous reservoir readouts, healthy only
    res = [Reservoir(seed=0), Reservoir(seed=1)]
    def feats(v):
        g = regime(v)
        return np.hstack([res[0].run(g[:, 0], washout=0),
                          res[1].run(g[:, 1], washout=0)])
    F, T = [], []
    for v in h_train:
        F.append(feats(v)[WASH:]); T.append(monitored(v)[WASH:])
    F, T = np.vstack(F), np.vstack(T)
    readouts, scale = [], []
    for j in range(len(mon)):
        ro = RidgeReadout().fit(F, T[:, j])
        scale.append(np.sqrt(np.mean((T[:, j] - ro.predict(F)) ** 2)))
        readouts.append(ro)
    scale = np.array(scale)
    print("residual scale", scale.round(3), flush=True)

    def profiles(v):
        """Per-readout residual ratio (riemann) and |z| (rms), after washout."""
        f = feats(v)[WASH:]
        pred = np.column_stack([ro.predict(f) for ro in readouts])
        resid = np.abs(monitored(v)[WASH:] - pred) / scale
        return resid, np.abs(monitored(v)[WASH:])

    def window_scores(prof):
        # rolling WIN window, mean log1p of per-channel RMS ratio
        out = []
        for e in range(WIN, len(prof) + 1):
            w = prof[e - WIN:e]
            out.append(float(np.mean(np.log1p(np.sqrt(np.mean(w ** 2, axis=0))))))
        return np.array(out)

    cache = {}
    def scores(v):
        if v not in cache:
            r, m = profiles(v)
            cache[v] = (window_scores(r), window_scores(m),
                        np.sqrt(np.mean(r[-WIN:] ** 2, axis=0)),
                        np.sqrt(np.mean(m[-WIN:] ** 2, axis=0)))
        return cache[v]

    val = [scores(v) for v in h_val]
    pcts = [90, 95, 97.5, 99, 99.5]
    thr = {name: {str(q): float(np.percentile(
        np.concatenate([s[i] for s in val]), q)) for q in pcts}
        for i, name in enumerate(["riemann_regime_conditioned", "rms"])}

    def eval_group(vehicles, i, q):
        th = thr[["riemann_regime_conditioned", "rms"][i]][str(q)]
        win_alarm, veh_alarm, final_alarm, leads_t, leads_n = [], [], [], [], []
        for v in vehicles:
            s = scores(v)[i]
            a = s > th
            win_alarm.append(a.mean()); veh_alarm.append(a.any())
            final_alarm.append(a[-1])
            if a.any():
                k = int(np.argmax(a))  # first alarm window end index
                tt = seqs[v]["t"][WASH:]
                leads_n.append(len(s) - 1 - k)
                leads_t.append(float(tt[-1] - tt[k + WIN - 1]))
        return {"window_alarm_rate": round(float(np.mean(win_alarm)), 4),
                "vehicle_alarm_rate": round(float(np.mean(veh_alarm)), 4),
                "final_window_alarm_rate": round(float(np.mean(final_alarm)), 4),
                "median_lead_readouts_before_end": (
                    None if not leads_n else float(np.median(leads_n))),
                "median_lead_time_step_before_end": (
                    None if not leads_t else round(float(np.median(leads_t)), 2)),
                "vehicles": len(vehicles)}

    tradeoff = {}
    for q in pcts:
        tradeoff[str(q)] = {}
        for i, name in enumerate(["riemann_regime_conditioned", "rms"]):
            tradeoff[str(q)][name] = {
                "healthy_test": eval_group(h_test, i, q),
                **{f"class_{c}": eval_group(fault[c], i, q) for c in (1, 2, 3, 4)},
                "all_fault": eval_group(
                    [v for c in (1, 2, 3, 4) for v in fault[c]], i, q)}
        print(q, json.dumps(tradeoff[str(q)]), flush=True)

    # isolation: time-to-failure bin, supervised centroids half/half
    isolation = {}
    for i, name in enumerate(["riemann_regime_conditioned", "rms"]):
        cent, test = {}, {}
        for c in (1, 2, 3, 4):
            vs = fault[c][:]
            rng.shuffle(vs)
            half = max(1, len(vs) // 2)
            cent[c] = np.mean([np.log1p(scores(v)[2 + i]) for v in vs[:half]], axis=0)
            test[c] = vs[half:]
        ok = tot = 0; per = {}
        for c in (1, 2, 3, 4):
            good = 0
            for v in test[c]:
                prof = np.log1p(scores(v)[2 + i])
                pred = min(cent, key=lambda k: np.linalg.norm(prof - cent[k]))
                good += pred == c
            per[f"class_{c}"] = round(good / max(1, len(test[c])), 3)
            ok += good; tot += len(test[c])
        isolation[name] = {**per, "overall": round(ok / tot, 3), "tested": tot}

    out = {"dataset": "SCANIA Component X validation segment, CC BY 4.0, "
                      "doi:10.5878/bnh5-ka77",
           "usable_vehicles": len(seqs),
           "healthy_split": {"train": len(h_train), "val": len(h_val),
                             "test": len(h_test)},
           "fault_vehicles": {str(c): len(fault[c]) for c in fault},
           "monitored_features": [hdr[2 + i] for i in mon],
           "regime_channels": ["log_dt", "log_total_counter_rate"],
           "window_readouts": WIN,
           "thresholds_healthy_val_percentile": thr,
           "tradeoff": tradeoff, "isolation_tte_bin": isolation}
    with open(os.path.join(HERE, "results_onroad.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(isolation, indent=2))


if __name__ == "__main__":
    main()
