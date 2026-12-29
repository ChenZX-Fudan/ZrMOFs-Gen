"""Two-segment design-weighted calibration on the 215 GCMC validation points.

Computes every number quoted in Responses 5-7 (v2) and writes
calibration_215_twoseg_summary.json.  Does not modify any existing file.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr, rankdata

# Repo layout: analysis/calibration/{data,output}/
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"          # read-only inputs
OUT = HERE / "output"         # generated / in-place updated tables
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(OUT / "co2_results_all215_calibrated.csv")
p = df["CGCNN"].values.astype(float)
y = df["RASPA"].values.astype(float)
w = df["weight"].values.astype(float)
s = df["stratum"].values.astype(int)
src = df["source"].values
m124 = src == "original124"
m91 = ~m124


def fit_k(p, y, w, k):
    X = np.c_[np.ones_like(p), p, np.maximum(p - k, 0.0)]
    sw = np.sqrt(w)
    b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return b, float(np.sum(w * (y - X @ b) ** 2))


def best_k(p, y, w, xatol=1e-10):
    return float(minimize_scalar(lambda k: fit_k(p, y, w, k)[1],
                                 bounds=(0.8, 2.8), method="bounded",
                                 options={"xatol": xatol}).x)


def fit2(p, y, w):
    k = best_k(p, y, w)
    b, sse = fit_k(p, y, w, k)
    return k, b, sse


def f2(x, k, b):
    return b[0] + b[1] * x + b[2] * np.maximum(x - k, 0.0)


def wls_lin(p, y, w):
    X = np.c_[p, np.ones_like(p)]
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def wmae(e, ww):
    return float(np.average(np.abs(e), weights=ww))


k, b, sse = fit2(p, y, w)
cal = f2(p, k, b)
bl = wls_lin(p, y, w)
cal_l = bl[0] * p + bl[1]
wym = np.average(y, weights=w)

out = {"model": "two-segment weighted (design weights), continuous knot",
       "n": int(len(y)), "n_eff": float(w.sum() ** 2 / (w ** 2).sum()),
       "knot": k,
       "b0": float(b[0]), "b1": float(b[1]), "b2": float(b[2]),
       "upper_slope": float(b[1] + b[2]),
       "upper_intercept": float(b[0] - b[2] * k),
       "lower_seg": "y = %.4f %+.4f x" % (b[0], b[1]),
       "upper_seg": "y = %.4f x %+.4f" % (b[1] + b[2], b[0] - b[2] * k),
       "wSSE": sse,
       "wSSE_linear": float(np.sum(w * (y - cal_l) ** 2)),
       "wR2": float(1 - np.sum(w * (y - cal) ** 2) / np.sum(w * (y - wym) ** 2)),
       "wR2_linear": float(1 - np.sum(w * (y - cal_l) ** 2) / np.sum(w * (y - wym) ** 2)),
       "wMAE_raw": wmae(y - p, w),
       "wMAE_two_seg": wmae(y - cal, w),
       "wMAE_linear": wmae(y - cal_l, w),
       "uMAE_raw": float(np.mean(np.abs(y - p))),
       "uMAE_two_seg": float(np.mean(np.abs(y - cal))),
       "uMAE_linear": float(np.mean(np.abs(y - cal_l))),
       "weighted_rho_raw": float(spearmanr(p, y).statistic),
       "weighted_ratio": float(np.sum(w * p) / np.sum(w * y))}

# strata weighted p/y ratio
ratios = {}
for j in range(6):
    m = s == j
    ratios[str(j)] = {"n": int(m.sum()),
                      "ratio": float(np.sum(w[m] * p[m]) / np.sum(w[m] * y[m]))}
out["stratum_ratio"] = ratios

# ---- LOO / 5-fold (two-segment, refit k and slopes in each fold)
loo = np.zeros(len(y))
for i in range(len(y)):
    m = np.ones(len(y), bool)
    m[i] = False
    kk, bb, _ = fit2(p[m], y[m], w[m])
    loo[i] = abs(y[i] - f2(p[i], kk, bb))
out["loo_weighted"] = float(np.average(loo, weights=w))
out["loo_unweighted"] = float(loo.mean())

rng = np.random.default_rng(0)
folds = np.zeros(len(y), int)
for st in range(6):
    idx = np.where(s == st)[0]
    rng.shuffle(idx)
    for j, i in enumerate(idx):
        folds[i] = j % 5
e5 = np.zeros(len(y))
for f in range(5):
    m = folds != f
    kk, bb, _ = fit2(p[m], y[m], w[m])
    e5[~m] = np.abs(y[~m] - f2(p[~m], kk, bb))
out["cv5_weighted"] = float(np.average(e5, weights=w))
out["cv5_unweighted"] = float(e5.mean())

# ---- prospective 124 -> 91 (two-segment refitted on 124 only)
k124, b124, _ = fit2(p[m124], y[m124], w[m124])
e91 = np.abs(y[m91] - f2(p[m91], k124, b124))
out["prospective"] = {
    "k": k124, "b0": float(b124[0]), "b1": float(b124[1]), "b2": float(b124[2]),
    "weighted_mae91": float(np.average(e91, weights=w[m91])),
    "unweighted_mae91": float(e91.mean()),
    "rho91": float(spearmanr(p[m91], y[m91]).statistic),
    "raw_uMAE91": float(np.mean(np.abs(y[m91] - p[m91]))),
    "lin_wls124": {"slope": float(wls_lin(p[m124], y[m124], w[m124])[0]),
                   "intercept": float(wls_lin(p[m124], y[m124], w[m124])[1])},
}
e91_lin = np.abs(y[m91] - (out["prospective"]["lin_wls124"]["slope"] * p[m91] +
                           out["prospective"]["lin_wls124"]["intercept"]))
out["prospective"]["lin_wls124_mae91"] = float(e91_lin.mean())

# ---- band hold-out (leave one stratum out)
ho = {}
for j in range(6):
    m = s == j
    kk, bb, _ = fit2(p[~m], y[~m], w[~m])
    e = np.abs(y[m] - f2(p[m], kk, bb))
    ho[str(j)] = {"n": int(m.sum()), "mae": float(e.mean()), "k": kk,
                  "rho": float(spearmanr(p[m], y[m]).statistic)}
out["band_holdout"] = ho
out["band_holdout_mae_range"] = [min(v["mae"] for v in ho.values()),
                                 max(v["mae"] for v in ho.values())]

# ---- bootstrap (stratified, 1000)
rng = np.random.default_rng(0)
groups = [np.where(s == j)[0] for j in range(6)]
bm, bk, bn, bknot124 = [], [], [], []
for _ in range(1000):
    idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
    kk, bb, _ = fit2(p[idx], y[idx], w[idx])
    bm.append(np.average(np.abs(y[idx] - f2(p[idx], kk, bb)), weights=w[idx]))
    bk.append(kk)
# bootstrap CIs for CV/prospective MAEs (resample residuals within strata)
def boot_ci(err, n=2000, seed=1):
    r = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        ii = np.concatenate([r.choice(g, len(g), replace=True) for g in groups])
        vals.append(np.average(err[ii], weights=w[ii]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

out["bootstrap"] = {
    "wMAE_ci": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
    "knot_ci": [float(np.percentile(bk, 2.5)), float(np.percentile(bk, 97.5))],
    "loo_ci": boot_ci(loo, seed=2),
    "cv5_ci": boot_ci(e5, seed=3),
}
# prospective CI on the 91 residuals, resampled within the 91 strata
r = np.random.default_rng(4)
s91 = s[m91]
g91 = [np.where(s91 == j)[0] for j in range(6)]
g91 = [g for g in g91 if g.size]
e91w = w[m91]
vals = []
for _ in range(2000):
    ii = np.concatenate([r.choice(g, len(g), replace=True) for g in g91])
    vals.append(np.average(e91[ii], weights=e91w[ii]))
out["bootstrap"]["prospective_ci"] = [float(np.percentile(vals, 2.5)),
                                      float(np.percentile(vals, 97.5))]

# ---- library (23,004) under the two-segment calibration
lib = pd.read_csv(DATA / "ZrMOFs_all_05bar_23004.csv")
pl = lib["average"].values.astype(float)
c = f2(pl, k, b)
names = lib["MOF_name"].values
topo = np.array(["fcu" if n.startswith("Zr12") else n.split("_v")[0] for n in names])
out["library"] = {
    "n": int(len(pl)),
    "cal_min": float(c.min()), "cal_median": float(np.median(c)),
    "cal_p95": float(np.percentile(c, 95)), "cal_max": float(c.max()),
    "gt08": int((c > 0.8).sum()), "gt09": int((c > 0.9).sum()),
    "gt10": int((c > 1.0).sum()),
    "pct_gt09": float(100 * (c > 0.9).mean()),
    "rho_raw_cal": float(spearmanr(pl, c).statistic),
    "top100_identical": bool(set(np.argsort(-pl)[:100]) == set(np.argsort(-c)[:100])),
}
fam = {}
for t in sorted(set(topo)):
    m = topo == t
    fam[t] = {"n": int(m.sum()), "gt09": int((c[m] > 0.9).sum()),
              "pct_gt09": float(100 * (c[m] > 0.9).mean()),
              "raw_median": float(np.median(pl[m])), "cal_max": float(c[m].max())}
out["library"]["family_gt09"] = fam

with open(OUT / "calibration_215_twoseg_summary.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(json.dumps(out, indent=2, ensure_ascii=False))
