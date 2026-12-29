# -*- coding: utf-8 -*-
"""Add the 2-segment monotone calibration (k ~ 1.683) as a NEW column.

Old columns are kept byte-for-byte (plain CSV append, no re-formatting):
  - co2_results_all215.csv / co2_results_all215_with_void_fraction.csv :
        keep `CGCNN_c` (weighted linear WLS), append `CGCNN_c_2seg`
  - co2_results_all215_calibrated.csv :
        keep `CGCNN_corr_wls` / _ols / _origin, append `CGCNN_corr_2seg`
  - ZrMOFs_all_05bar_23004_calibrated.csv :
        keep `CGCNN_corr_wls` / _ols / _origin, append `CGCNN_corr_2seg`

Knot and coefficients are refit from co2_results_all215_calibrated.csv with the
design weights, exactly as in CO2_results_all215_2seg.py and twoseg_215_stats.py.
Idempotent: re-running replaces only the appended column.
Pre-change backups: <name>.bak_before_2seg
"""
import csv
import os
import shutil

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
P_CAL = os.path.join(OUT, "co2_results_all215_calibrated.csv")
P_LIB = os.path.join(OUT, "ZrMOFs_all_05bar_23004_calibrated.csv")


def fit_2seg(p, y, w):
    def fit_k(k):
        X = np.c_[np.ones_like(p), p, np.maximum(p - k, 0.0)]
        sw = np.sqrt(w)
        b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        return b, float(np.sum(w * (y - X @ b) ** 2))

    ks = np.linspace(0.8, 2.8, 401)
    k0 = ks[int(np.argmin([fit_k(k)[1] for k in ks]))]
    k = float(minimize_scalar(lambda k: fit_k(k)[1], bounds=(k0 - 0.05, k0 + 0.05),
                              method="bounded", options={"xatol": 1e-10}).x)
    return k, fit_k(k)[0]


cal = pd.read_csv(P_CAL)
k, (b0, b1, b2) = fit_2seg(cal["CGCNN"].to_numpy(float),
                           cal["RASPA"].to_numpy(float),
                           cal["weight"].to_numpy(float))
print("k=%.6f  b0=%.6f b1=%.6f b2=%.6f  upper=%.6f x %+.6f"
      % (k, b0, b1, b2, b1 + b2, b0 - b2 * k))


def cal2seg(x):
    x = float(x)
    return b0 + b1 * x + b2 * max(x - k, 0.0)


def append_column(path, src_col, new_col, fmt="%.9f"):
    bak = path + ".bak_before_2seg"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
        print("backup ->", os.path.basename(bak))
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    head, body = rows[0], [r for r in rows[1:] if r]
    if src_col not in head:
        raise KeyError("%s missing %s" % (os.path.basename(path), src_col))
    if new_col in head:  # idempotent: drop the old appended column
        j = head.index(new_col)
        head = head[:j] + head[j + 1:]
        body = [r[:j] + r[j + 1:] for r in body]
    si = head.index(src_col)
    body = [r + [fmt % cal2seg(r[si])] for r in body]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(head + [new_col])
        w.writerows(body)
    print("updated %-50s +%s (n=%d)" % (os.path.basename(path), new_col, len(body)))


if __name__ == "__main__":
    for path, src, new in [
        (P_CAL, "CGCNN", "CGCNN_corr_2seg"),
        (os.path.join(OUT, "co2_results_all215.csv"), "CGCNN", "CGCNN_c_2seg"),
        (os.path.join(OUT, "co2_results_all215_with_void_fraction.csv"), "CGCNN", "CGCNN_c_2seg"),
        (P_LIB, "average", "CGCNN_corr_2seg"),
    ]:
        append_column(path, src, new)
