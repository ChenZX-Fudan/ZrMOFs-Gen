"""318 -> 261 去重构成 + MOSES 式 SNN 指标。

输入：output/Table_S_per_linker_318.csv、output/CoreMOF2019_carboxylate_reference.csv
"""
import os
import numpy as np
import pandas as pd
from collections import Counter
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')
HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.environ.get('ZRMOFS_GEN_NOVELTY_OUT') or os.path.join(HERE, 'output')

t = pd.read_csv(DIR + '/Table_S_per_linker_318.csv')
cnt = Counter(t.canonical)
dups = {k: v for k, v in cnt.items() if v > 1}

print('files                 :', len(t))
print('distinct molecules    :', len(cnt))
print('groups with repeats   :', len(dups))
print('files removed         :', len(t) - len(cnt))
print('group size histogram  :', dict(sorted(Counter(dups.values()).items())))

u = t.drop_duplicates('canonical').reset_index(drop=True)
ref = pd.read_csv(DIR + '/CoreMOF2019_carboxylate_reference.csv')

def fps(smiles, r=3, n=2048):
    return [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), r, n) for s in smiles]

gf = fps(u.canonical)
rf = fps(ref.can)

mx = np.array([max(DataStructs.BulkTanimotoSimilarity(f, rf)) for f in gf])
print()
print('SNN (mean max Tanimoto, all 261) : %.3f' % mx.mean())
print('median / IQR                     : %.3f (%.3f-%.3f)' % (np.median(mx), np.percentile(mx, 25), np.percentile(mx, 75)))
ne = mx[mx < 1]
print('SNN excluding 3 exact matches    : %.3f  (n=%d)' % (ne.mean(), len(ne)))

M = np.array([DataStructs.BulkTanimotoSimilarity(f, rf) for f in rf])
np.fill_diagonal(M, -1)
nn = M.max(axis=1)
print()
print('reference leave-one-out NN       : mean %.3f  median %.3f  p5 %.3f' % (nn.mean(), np.median(nn), np.percentile(nn, 5)))
