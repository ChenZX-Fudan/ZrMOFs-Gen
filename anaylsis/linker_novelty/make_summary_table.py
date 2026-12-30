"""输出 SI 汇总表（数量 / 值），供正文与 SI 直接引用。

口径（2026-12-03）：分子层面的统计一律用 261 个构成不同的分子；文件计数用 318。
不输出任何"低于/高于某个相似度阈值"的行——正文不使用阈值判定。
"""
import os
import json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('ZRMOFS_GEN_NOVELTY_OUT') or os.path.join(HERE, 'output')
DATA = os.environ.get('ZRMOFS_GEN_NOVELTY_DATA') or os.path.join(HERE, 'data')
SA = os.path.join(DATA, 'ligand_sa_sc.csv')

t = pd.read_csv(f'{OUT}/Table_S_per_linker_318.csv')
u = t.drop_duplicates('canonical').reset_index(drop=True)
s = json.load(open(f'{OUT}/summary_318.json'))

n_file, n_mol = len(t), len(u)
sim = u.sim_r3.values
snn = sim.mean()
snn_nb = sim[sim < 1].mean()
core = s['core_self']['r3']

# SAscore / SCscore（261 分子口径）
d = pd.read_csv(SA)
d = d[d.status.astype(str).str.lower().str.startswith('ok')].copy()
d['can'] = [Chem.MolToSmiles(Chem.MolFromSmiles(x)) if Chem.MolFromSmiles(x) else None
            for x in d.smiles]
ds = d.dropna(subset=['can']).drop_duplicates('can')
sa, sc = ds.sa_score.astype(float), ds.sc_score.astype(float)
r_sasc = np.corrcoef(sa, sc)[0, 1]

# 长度分档：两个羧基碳之间的最长键数（≤6 / 7–10 / ≥11）
PAT = Chem.MolFromSmarts('C(=O)[O,N]')


def span(smi):
    m = Chem.MolFromSmiles(smi)
    idx = sorted({a[0] for a in m.GetSubstructMatches(PAT)})
    dm = Chem.GetDistanceMatrix(m)
    return int(max(dm[i][j] for i in idx for j in idx))


b = u.canonical.map(span)
bins = ((b <= 6).sum(), ((b >= 7) & (b <= 10)).sum(), (b >= 11).sum())
bins_pct = [100 * x / n_mol for x in bins]

rows = [
    ('Generated linker files carried forward', f'{n_file}'),
    ('Constitutionally distinct molecules (canonical SMILES)', f'{n_mol}'),
    ('CoreMOF2019 Zr-MOFs', '167'),
    ('Unique linker graphs extracted by MOFid', f"{s['core']['unique']}"),
    ('Carboxylate-linked reference linkers (>=2 COOH after normalisation)',
     f"{s['core']['carboxylate']}"),
    ('Identical to a CoreMOF2019 linker',
     f"3 of {n_mol} (1.1%): BDC, BPDC, TPDC (benchmarks)"),
    ('No identical counterpart', f"{n_mol - 3} of {n_mol} ({100*(n_mol-3)/n_mol:.1f}%)"),
    ('Max Tanimoto to CoreMOF2019 (Morgan r=3), median (IQR)',
     f"{np.median(sim):.2f} ({np.percentile(sim,25):.2f}-{np.percentile(sim,75):.2f})"),
    ('Same, r=2, median (IQR)',
     f"{s['unique']['r2']['median']:.2f} "
     f"({s['unique']['r2']['q1']:.2f}-{s['unique']['r2']['q3']:.2f})"),
    ('SNN (mean of the per-linker maxima), r=3', f'{snn:.3f}'),
    ('Same, excluding the 3 benchmark linkers', f'{snn_nb:.3f}'),
    ('Highest value among the non-identical linkers', f'{sim[sim < 1].max():.3f}'),
    ('Linkers between that value and 1.00', f'{int(((sim > sim[sim < 1].max()) & (sim < 1)).sum())}'),
    ('CoreMOF2019 nearest-neighbour to itself, median (IQR), r=3',
     f"{core['median']:.2f} ({core['q1']:.2f}-{core['q3']:.2f})"),
    ('SNN of the reference set against itself, r=3', f"{core['mean']:.3f}"),
    ('Same, r=2, median (IQR)',
     f"{s['core_self']['r2']['median']:.2f} "
     f"({s['core_self']['r2']['q1']:.2f}-{s['core_self']['r2']['q3']:.2f})"),
    ('Size-matched max Tanimoto (+-25% heavy atoms), median (IQR); auxiliary, not used',
     f"{s['unique']['sizematched']['median']:.2f} "
     f"({s['unique']['sizematched']['q1']:.2f}-{s['unique']['sizematched']['q3']:.2f})"),
    ('Distinct Bemis-Murcko scaffolds', f"{s['scaffolds']['n_distinct']}"),
    ('Scaffolds absent from CoreMOF2019',
     f"{s['scaffolds']['absent']} ({s['scaffolds']['absent_pct']}%)"),
    ('Molecules carrying a scaffold absent from CoreMOF2019',
     f"{s['scaffolds']['linkers_with_absent']} of {n_mol} "
     f"({s['scaffolds']['linkers_with_absent_pct']}%)"),
    ('Length bin, longest span between two carboxylate carbons (<=6 / 7-10 / >=11)',
     f"{bins[0]} / {bins[1]} / {bins[2]} "
     f"({bins_pct[0]:.1f} / {bins_pct[1]:.1f} / {bins_pct[2]:.1f}%)"),
    ('Identical to an hMOF linker (sanity check only)',
     f"{s['unique']['exact_hMOF']} of {n_mol} ({s['unique']['exact_hMOF_pct']}%)"),
    ('Reference set including metallo-porphyrin linkers (valence-relaxed)',
     f"{s['core']['carboxylate_loose']}; median unchanged "
     f"({s['unique']['loose_ref_median']:.3f})"),
    ('SAscore, mean +- sd (median, range)',
     f'{sa.mean():.2f} +- {sa.std():.2f} ({sa.median():.2f}, {sa.min():.2f}-{sa.max():.2f})'),
    ('SCscore, mean +- sd (median, range)',
     f'{sc.mean():.2f} +- {sc.std():.2f} ({sc.median():.2f}, {sc.min():.2f}-{sc.max():.2f})'),
    ('Correlation between SAscore and SCscore', f'{r_sasc:.2f}'),
]

pd.DataFrame(rows, columns=['Quantity', 'Value']).to_csv(
    f'{OUT}/Table_S_linker_similarity_summary_318.csv', index=False)

print(f'files {n_file}  molecules {n_mol}')
print(f'SNN {snn:.3f}  (no benchmarks {snn_nb:.3f})  core-self SNN {core["mean"]:.3f}')
print(f'length bins {bins}  pct {[round(x,1) for x in bins_pct]}')
print(f'SA {sa.mean():.2f}+-{sa.std():.2f}  SC {sc.mean():.2f}+-{sc.std():.2f}  r {r_sasc:.3f}')
print('written Table_S_linker_similarity_summary_318.csv')
