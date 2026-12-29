"""Merge 124 + 39 + 52 GCMC results into 215, refit calibration, library stats.

Inputs (all in this directory):
  co2_results_all124_renamed.csv   124 original (no _pacman suffix, RASPA=abs mol/kg)
  co2_results_39.csv                39 of the supplementary 91
  co2_results_52.csv                52 of the supplementary 91
  ZrMOFs_all_05bar_23004.csv       library predictions (average = CGCNN ensemble mean)

Design weights (as in Response4): library top-58 among top-60 census weight 1;
remaining library split into five prediction quintiles, weight = N_stratum / n_stratum.

Outputs:
  co2_results_all215.csv
  co2_results_all215_calibrated.csv
  ZrMOFs_all_05bar_23004_calibrated.csv
  calibration_215_summary.md
"""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, rankdata

# All inputs/outputs live next to this script (analysis/calibration/).
BASE = str(Path(__file__).resolve().parent)
P124 = BASE + '/co2_results_all124_renamed.csv'
FILES = [('added39', BASE + '/co2_results_39.csv'),
         ('added52', BASE + '/co2_results_52.csv')]
POP = BASE + '/ZrMOFs_all_05bar_23004.csv'


def rd(p):
    with open(p, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def wls(p, y, w):
    A = np.c_[p, np.ones_like(p)] * np.sqrt(w)[:, None]
    return np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)[0]


def ols(p, y):
    return np.linalg.lstsq(np.c_[p, np.ones_like(p)], y, rcond=None)[0]


def wsp(a, b, w):
    ra = rankdata(a)
    rb = rankdata(b)
    ma, mb = np.average(ra, weights=w), np.average(rb, weights=w)
    return (np.average((ra - ma) * (rb - mb), weights=w) /
            np.sqrt(np.average((ra - ma) ** 2, weights=w) *
                    np.average((rb - mb) ** 2, weights=w)))


def topo(n):
    return 'fcu' if n.startswith('Zr12') else n.split('_v')[0]


# ---------------------------------------------------------------- load
pop = {}
with open(POP, newline='', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        pop[r['MOF_name']] = float(r['average'])

rows = []
for r in rd(P124):
    rows.append(dict(
        MOF_name=r['MOF_name'], porosity=r['porosity'], RASPA=r['RASPA'],
        exc=r['CO2_loading_exc_mol_kg'], abs_uc=r['CO2_loading_abs_mol_uc'],
        exc_uc=r['CO2_loading_exc_mol_uc'], status=r['status'],
        CGCNN=r['CGCNN'], source='original124'))
for tag, path in FILES:
    for r in rd(path):
        n = r['MOF_name'][:-7] if r['MOF_name'].endswith('_pacman') else r['MOF_name']
        assert n in pop, n
        rows.append(dict(
            MOF_name=n, porosity=r['porosity'],
            RASPA=r['CO2_loading_abs_mol_kg'], exc=r['CO2_loading_exc_mol_kg'],
            abs_uc=r['CO2_loading_abs_mol_uc'], exc_uc=r['CO2_loading_exc_mol_uc'],
            status=r['status'], CGCNN=repr(pop[n]), source=tag))

assert len(rows) == 215, len(rows)
assert len({r['MOF_name'] for r in rows}) == 215
assert all(r['status'] == 'success' for r in rows)

# ---------------------------------------------------------------- weights
ranked = sorted(pop.items(), key=lambda kv: -kv[1])
top60 = set(k for k, _ in ranked[:60])
rest = ranked[60:]
rp = np.array([v for _, v in rest])
edges = np.quantile(rp, [0, .2, .4, .6, .8, 1.0])
edges[0] -= 1e-9
edges[-1] += 1e-9


def stratum(v):
    return int(min(np.searchsorted(edges, v, side='right') - 1, 4)) + 1


pc = {s: sum(1 for k, v in rest if stratum(v) == s) for s in range(1, 6)}
name = np.array([r['MOF_name'] for r in rows])
p = np.array([float(r['CGCNN']) for r in rows])
y = np.array([float(r['RASPA']) for r in rows])
sarr = np.array([0 if n in top60 else stratum(v) for n, v in zip(name, p)])
sc = {s: int(np.sum((sarr == s))) for s in range(1, 6)}
w = np.array([1.0 if s == 0 else pc[s] / sc[s] for s in sarr])

# ---------------------------------------------------------------- fits
aw, bw = wls(p, y, w)                  # design-weighted (primary)
au, bu = ols(p, y)                     # unweighted
a0 = float((w * p @ y) / (w * p @ p))  # weighted, through origin
corr_w = aw * p + bw
corr_u = au * p + bu
corr_0 = a0 * p

# bootstrap CI (by-stratum resampling)
rng = np.random.default_rng(0)
by = [np.where(sarr == s)[0] for s in range(6)]
boot_slope, boot_int, boot_mae, boot_rho = [], [], [], []
for _ in range(2000):
    idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in by])
    aa, bb = wls(p[idx], y[idx], w[idx])
    boot_slope.append(aa)
    boot_int.append(bb)
    boot_mae.append(np.average(np.abs(y[idx] - (aa * p[idx] + bb)), weights=w[idx]))
    boot_rho.append(wsp(p[idx], y[idx], w[idx]))

# CV
loo = np.zeros(len(y))
for i in range(len(y)):
    m = np.ones(len(y), bool)
    m[i] = False
    aa, bb = wls(p[m], y[m], w[m])
    loo[i] = abs(y[i] - (aa * p[i] + bb))

folds = np.zeros(len(y), int)
for s in range(6):
    idx = np.where(sarr == s)[0]
    rng.shuffle(idx)
    for j, i in enumerate(idx):
        folds[i] = j % 5
e5 = []
for k in range(5):
    m = folds != k
    aa, bb = wls(p[m], y[m], w[m])
    e5.extend(zip(np.abs(y[~m] - (aa * p[~m] + bb)), w[~m]))

# prospective: original 124 -> 91
m124 = np.array([r['source'] == 'original124' for r in rows])
m91 = ~m124
a124, b124 = ols(p[m124], y[m124])
pro_mae = float(np.mean(np.abs(y[m91] - (a124 * p[m91] + b124))))
pro_rho = float(spearmanr(p[m91], y[m91]).statistic)

# band holdout
ho = []
for s in range(6):
    m = sarr == s
    aa, bb = wls(p[~m], y[~m], w[~m])
    ho.append(float(np.mean(np.abs(y[m] - (aa * p[m] + bb)))))

# ---------------------------------------------------------------- write merged
cols = ['MOF_name', 'porosity', 'RASPA', 'CO2_loading_exc_mol_kg',
        'CO2_loading_abs_mol_uc', 'CO2_loading_exc_mol_uc', 'status', 'CGCNN']
with open(BASE + '/co2_results_all215.csv', 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(cols)
    for r in rows:
        wr.writerow([r['MOF_name'], r['porosity'], '%.9f' % float(r['RASPA']),
                     '%.9f' % float(r['exc']), '%.8f' % float(r['abs_uc']),
                     '%.8f' % float(r['exc_uc']), r['status'], r['CGCNN'] if r['source']=='original124' else '%.10f' % float(r['CGCNN'])])

with open(BASE + '/co2_results_all215_calibrated.csv', 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(cols + ['source', 'topology', 'stratum', 'weight',
                        'CGCNN_corr_wls', 'CGCNN_corr_ols', 'CGCNN_corr_origin'])
    for i, r in enumerate(rows):
        wr.writerow([r['MOF_name'], r['porosity'], '%.9f' % float(r['RASPA']),
                     '%.9f' % float(r['exc']), '%.8f' % float(r['abs_uc']),
                     '%.8f' % float(r['exc_uc']), r['status'], r['CGCNN'] if r['source']=='original124' else '%.10f' % float(r['CGCNN']),
                     r['source'], topo(r['MOF_name']), int(sarr[i]),
                     '%.4f' % w[i], '%.6f' % corr_w[i], '%.6f' % corr_u[i],
                     '%.6f' % corr_0[i]])

# library calibrated predictions (new file; original untouched)
lib = rd(POP)
allp = np.array([pop[r['MOF_name']] for r in lib])
with open(BASE + '/ZrMOFs_all_05bar_23004_calibrated.csv', 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['MOF_name', 'average', 'CGCNN_corr_wls', 'CGCNN_corr_ols', 'CGCNN_corr_origin'])
    for i, r in enumerate(lib):
        v = allp[i]
        wr.writerow([r['MOF_name'], r['average'], '%.6f' % (aw * v + bw),
                     '%.6f' % (au * v + bu), '%.6f' % (a0 * v)])

stats = {
    'n': 215, 'n_weighted': int(round(w.sum() ** 2 / (w ** 2).sum())),
    'wls': {'slope': aw, 'intercept': bw,
            'slope_ci': [float(np.percentile(boot_slope, 2.5)), float(np.percentile(boot_slope, 97.5))],
            'intercept_ci': [float(np.percentile(boot_int, 2.5)), float(np.percentile(boot_int, 97.5))]},
    'ols': {'slope': au, 'intercept': bu},
    'origin_slope': a0,
    'weighted_mae_raw': float(np.average(np.abs(y - p), weights=w)),
    'weighted_mae_wls': float(np.average(np.abs(y - corr_w), weights=w)),
    'weighted_mae_ols': float(np.average(np.abs(y - corr_u), weights=w)),
    'weighted_mae_wls_ci': [float(np.percentile(boot_mae, 2.5)), float(np.percentile(boot_mae, 97.5))],
    'unweighted_mae_raw': float(np.mean(np.abs(y - p))),
    'unweighted_mae_wls': float(np.mean(np.abs(y - corr_w))),
    'unweighted_mae_ols': float(np.mean(np.abs(y - corr_u))),
    'weighted_rho_raw': wsp(p, y, w),
    'weighted_rho_ci': [float(np.percentile(boot_rho, 2.5)), float(np.percentile(boot_rho, 97.5))],
    'plain_rho_raw': float(spearmanr(p, y).statistic),
    'weighted_ratio_p_over_y': float(np.sum(w * p) / np.sum(w * y)),
    'loo_unweighted_mae': float(loo.mean()),
    'loo_weighted_mae': float(np.average(loo, weights=w)),
    'cv5_unweighted_mae': float(np.mean([e for e, _ in e5])),
    'cv5_weighted_mae': float(np.average([e for e, _ in e5], weights=[ww for _, ww in e5])),
    'prospective_fit124': {'slope': a124, 'intercept': b124, 'mae91': pro_mae, 'rho91': pro_rho},
    'band_holdout_mae': ho,
    'strata': {str(s): {'n': int((sarr == s).sum()), 'library': pc.get(s, 60),
                        'weight': 1.0 if s == 0 else pc[s] / sc[s]} for s in range(6)},
}
json.dump(stats, open(BASE + '/calibration_215_summary.json', 'w'), indent=2, ensure_ascii=False)

# ---------------------------------------------------------------- report
with open(BASE + '/calibration_215_summary.md', 'w', encoding='utf-8') as f:
    W = f.write
    W('# 215 GCMC 汇总与校正\n\n')
    W('数据：124 原始 + 39 + 52 补充 = 215 条，全部 success，无重复、无 overlap。\n\n')
    W('## 校正拟合\n\n')
    W('| 口径 | 公式 | 加权 MAE(校正后) | 未加权 MAE(校正后) |\n|---|---|---|---|\n')
    W('| 设计加权 WLS（主用） | %.4f x %+.4f | %.4f | %.4f |\n' % (aw, bw, stats['weighted_mae_wls'], stats['unweighted_mae_wls']))
    W('| 加权过原点 | %.4f x | %.4f | %.4f |\n' % (a0, np.average(np.abs(y - corr_0), weights=w), np.mean(np.abs(y - corr_0))))
    W('| 未加权 OLS（215） | %.4f x %+.4f | %.4f | %.4f |\n' % (au, bu, stats['weighted_mae_ols'], stats['unweighted_mae_ols']))
    W('| 旧 124 未加权 | 0.5011 x -0.0345 | — | — |\n\n')
    W('加权斜率 95%% CI [%.4f, %.4f]，截距 95%% CI [%.4f, %.4f]；加权 MAE 95%% CI [%.4f, %.4f]。\n\n'
      % (*stats['wls']['slope_ci'], *stats['wls']['intercept_ci'], *stats['weighted_mae_wls_ci']))
    W('## 检验\n\n')
    W('- 加权 ρ（raw vs GCMC）= %.3f，95%% CI [%.3f, %.3f]；未加权 ρ = %.3f。\n' % (stats['weighted_rho_raw'], *stats['weighted_rho_ci'], stats['plain_rho_raw']))
    W('- 校正后 ρ(raw, corrected) = 1.0000（严格单调）。\n')
    W('- LOO MAE：未加权 %.4f / 加权 %.4f；5-fold：未加权 %.4f / 加权 %.4f。\n' % (stats['loo_unweighted_mae'], stats['loo_weighted_mae'], stats['cv5_unweighted_mae'], stats['cv5_weighted_mae']))
    W('- 前瞻（124 拟合 → 91 检验）：MAE = %.4f，ρ = %.3f。\n' % (pro_mae, pro_rho))
    W('- 留一带 MAE：%.3f–%.3f（各带：%s）。\n' % (min(ho), max(ho), ', '.join('%.3f' % x for x in ho)))
    W('- 加权 CGCNN/GCMC ratio = %.2f。\n\n' % stats['weighted_ratio_p_over_y'])
    W('## 分带\n\n| 层 | n | 权重 | 带内 ρ | MAE(raw) | MAE(校正) |\n|---|---|---|---|---|---|\n')
    for s in range(6):
        m = sarr == s
        W('| %s | %d | %.1f | %.3f | %.3f | %.3f |\n' % (
            'top-60' if s == 0 else 'Q%d' % s, m.sum(), w[m].mean(),
            spearmanr(p[m], y[m]).statistic, np.mean(abs(y[m] - p[m])),
            np.mean(abs(y[m] - corr_w[m]))))
    W('\n## 库内（23,004）校正后\n\n| 口径 | 范围 | 中位 | >0.9 | >0.8 |\n|---|---|---|---|---|\n')
    for tag, aa, bb in [('WLS', aw, bw), ('OLS', au, bu), ('过原点', a0, 0.0)]:
        c = aa * allp + bb
        W('| %s | %.3f–%.3f | %.3f | %d (%.2f%%) | %.2f%% |\n' % (
            tag, c.min(), c.max(), np.median(c), (c > 0.9).sum(), 100 * (c > 0.9).mean(), 100 * (c > 0.8).mean()))
print(json.dumps(stats, indent=2, ensure_ascii=False))
