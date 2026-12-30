"""318 个 linker 与 CoreMOF2019 Zr-MOF 配体的比较（最终版，Morgan r = 3）。

本脚本是论文 Tanimoto 系数与 Bemis-Murcko scaffold 分析的来源：
  - Tanimoto: Morgan 指纹 (r=3, 2048 bit; 另有 r=2 对照) + BulkTanimotoSimilarity
  - Bemis-Murcko scaffold: RDKit MurckoScaffold.MurckoScaffoldSmiles，判定生成的
    scaffold 是否出现在 CoreMOF2019 参照集的 scaffold 集合中

参照集：data/mofid_results_CoreMOF2019Zr.csv（167 个 Zr-MOF 的 MOFid 配体 SMILES）
         -> 拆分为单组分 -> 羧酸根还原为 -COOH -> 去重 -> 取 >=2 个 COOH 的羧酸配体
生成集：data/ligand_cooh_smiles.csv（318 个文件，连接点已还原为 -COOH）
           文件级 318；按 canonical SMILES 去重后 261 个不同分子
输出：output/（Table_S_per_linker_318.csv, CoreMOF2019_carboxylate_reference.csv,
      summary_318.json）
"""
import os, ast, json
from collections import Counter
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('ZRMOFS_GEN_NOVELTY_DATA') or os.path.join(HERE, 'data')
OUT = os.environ.get('ZRMOFS_GEN_NOVELTY_OUT') or os.path.join(HERE, 'output')
GEN = os.path.join(DATA, 'ligand_cooh_smiles.csv')
REGIME = os.path.join(DATA, '_regime_check.csv')
CORE = os.path.join(DATA, 'mofid_results_CoreMOF2019Zr.csv')
HMOF = os.path.join(DATA, 'mofid_results_hMOF.csv')
CO2H = Chem.MolFromSmarts('[CX3](=O)[OX2H1]')
CO2H_LOOSE = Chem.MolFromSmarts('[CX3](=O)[OX1,OX1-,OX2H1]')


# ---------- 参照集 ----------
def neutralize_strict(mol):
    if mol is None:
        return None
    m = Chem.RWMol(mol)
    for a in m.GetAtoms():
        if a.GetSymbol() == 'O' and a.GetFormalCharge() == -1 and a.GetDegree() == 1:
            a.SetFormalCharge(0)
            a.SetNumExplicitHs(a.GetNumExplicitHs() + 1)
            a.SetNoImplicit(True)
    mm = m.GetMol()
    try:
        Chem.SanitizeMol(mm)
    except Exception:
        return None
    return mm


def neutralize_loose(mol):
    """含金属的卟啉/酞菁：跳过价态检查，尽量把 [O-] 变成 OH。"""
    if mol is None:
        return None
    m = Chem.RWMol(mol)
    for a in m.GetAtoms():
        if a.GetSymbol() == 'O' and a.GetFormalCharge() == -1 and a.GetDegree() == 1:
            a.SetFormalCharge(0)
            a.SetNumExplicitHs(a.GetNumExplicitHs() + 1)
            a.SetNoImplicit(True)
    mm = m.GetMol()
    try:
        Chem.SanitizeMol(mm, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^
                         Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    except Exception:
        return None
    return mm


def components(csv, col='SMILES_Linkers'):
    d = pd.read_csv(csv)
    out = []
    for _, r in d.iterrows():
        try:
            lst = ast.literal_eval(str(r[col]))
        except Exception:
            continue
        if isinstance(lst, str):
            lst = [lst]
        for smi in lst:
            out += [c for c in str(smi).split('.') if c.strip()]
    return out


def build_reference(loose=False):
    recs = []
    for comp in components(CORE):
        m = Chem.MolFromSmiles(comp)
        if m is None:
            if not loose:
                continue
            m = Chem.MolFromSmiles(comp, sanitize=False)
            if m is None:
                continue
        m2 = neutralize_loose(m) if loose else neutralize_strict(m)
        if m2 is None:
            continue
        pat = CO2H_LOOSE if loose else CO2H
        recs.append((comp, Chem.MolToSmiles(m2), len(m2.GetSubstructMatches(pat)), m2))
    t = pd.DataFrame(recs, columns=['raw', 'can', 'cooh', 'mol']).drop_duplicates('can')
    return t


def fp(m, r=3, nb=2048):
    return AllChem.GetMorganFingerprintAsBitVect(m, r, nBits=nb)


def maxsim(q, refs):
    s = DataStructs.BulkTanimotoSimilarity(q, refs)
    k = int(np.argmax(s))
    return float(s[k]), k


def dist(x):
    x = np.asarray([v for v in x if v == v], float)
    return dict(n=int(len(x)), mean=round(float(x.mean()), 3),
                sd=round(float(x.std(ddof=1)), 3),
                median=round(float(np.median(x)), 3),
                q1=round(float(np.percentile(x, 25)), 3),
                q3=round(float(np.percentile(x, 75)), 3),
                pmin=round(float(x.min()), 3), pmax=round(float(x.max()), 3))


def main():
    os.makedirs(OUT, exist_ok=True)
    ref = build_reference(False)
    refc = ref[ref.cooh >= 2].reset_index(drop=True)
    refl = build_reference(True)
    refcl = refl[refl.cooh >= 2].reset_index(drop=True)
    print(f'CoreMOF2019: MOFs=167  unique linker graphs={len(ref)}  carboxylate={len(refc)}'
          f'  (loose parse: {len(refl)} / {len(refcl)})')

    ref_mols, ref_fps3 = list(refc.mol), [fp(m, 3) for m in refc.mol]
    ref_fps2 = [fp(m, 2) for m in refc.mol]
    ref_ha = np.array([m.GetNumHeavyAtoms() for m in ref_mols])
    ls_mols, ls_fps3 = list(refcl.mol), [fp(m, 3) for m in refcl.mol]

    self3 = []
    for i, f in enumerate(ref_fps3):
        s = DataStructs.BulkTanimotoSimilarity(f, ref_fps3)
        s[i] = -1
        self3.append(max(s))
    self2 = []
    for i, f in enumerate(ref_fps2):
        s = DataStructs.BulkTanimotoSimilarity(f, ref_fps2)
        s[i] = -1
        self2.append(max(s))

    ref_scaf = set()
    for m in ref_mols:
        ref_scaf.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
    ls_scaf = set()
    for m in ls_mols:
        try:
            ls_scaf.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
        except Exception:
            pass

    homf = set()
    for comp in components(HMOF):
        m = neutralize_strict(Chem.MolFromSmiles(comp))
        if m is not None:
            homf.add(Chem.MolToSmiles(m))

    gen = pd.read_csv(GEN)
    reg = pd.read_csv(REGIME).set_index('file')
    rows = []
    for _, r in gen.iterrows():
        m = Chem.MolFromSmiles(r['smiles'])
        f3, f2 = fp(m, 3), fp(m, 2)
        s3, k3 = maxsim(f3, ref_fps3)
        s2, _ = maxsim(f2, ref_fps2)
        ls3, _ = maxsim(f3, ls_fps3)
        ha = m.GetNumHeavyAtoms()
        sel = [i for i in range(len(ref_mols)) if 0.75 * ha <= ref_ha[i] <= 1.25 * ha]
        s3sz = (max(DataStructs.BulkTanimotoSimilarity(f3, [ref_fps3[i] for i in sel]))
                if sel else np.nan)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        can = Chem.MolToSmiles(m)
        rows.append(dict(
            file=r['file'], smiles=r['smiles'], canonical=can,
            heavy_atoms=ha, n_cooh=int(r['n_cooh']),
            regime=reg.loc[r['file'], 'regime'] if r['file'] in reg.index else '',
            murcko=scaf,
            sim_r3=round(s3, 4), sim_r2=round(s2, 4),
            sim_r3_sizematched=round(float(s3sz), 4),
            sim_r3_looseref=round(ls3, 4),
            nearest_core=refc.can[k3],
            exact=can in set(refc.can),
            scaffold_present=scaf in ref_scaf,
            scaffold_present_loose=scaf in ls_scaf,
            exact_hMOF=can in homf,
        ))
    t = pd.DataFrame(rows)
    u = t.drop_duplicates('canonical').reset_index(drop=True)

    def block(x):
        return dict(identical=int(x.exact.sum()),
                    identical_smiles=x.loc[x.exact, 'canonical'].tolist(),
                    r3=dist(x.sim_r3), r2=dist(x.sim_r2),
                    lt04=int((x.sim_r3 < 0.4).sum()),
                    lt04_pct=round(100 * (x.sim_r3 < 0.4).mean(), 1),
                    lt06=int((x.sim_r3 < 0.6).sum()),
                    lt06_pct=round(100 * (x.sim_r3 < 0.6).mean(), 1),
                    ge06=int((x.sim_r3 >= 0.6).sum()),
                    ge06_list=x.loc[x.sim_r3 >= 0.6, ['file', 'sim_r3', 'exact']]
                              .to_dict('records'),
                    max_nonident=round(float(x.loc[~x.exact, 'sim_r3'].max()), 3),
                    sizematched=dist(x.sim_r3_sizematched),
                    loose_ref_median=round(float(np.median(x.sim_r3_looseref)), 3),
                    exact_hMOF=int(x.exact_hMOF.sum()),
                    exact_hMOF_pct=round(100 * x.exact_hMOF.mean(), 1))

    scaf_u = u.drop_duplicates('murcko')
    summ = dict(
        n_files=int(len(t)), n_unique=int(len(u)),
        core=dict(mofs=167, unique=len(ref), carboxylate=len(refc),
                  unique_loose=len(refl), carboxylate_loose=len(refcl)),
        files=block(t), unique=block(u),
        core_self=dict(r3=dist(self3), r2=dist(self2),
                       n_identical_pairs=int(sum(1 for v in self3 if v >= 0.999))),
        scaffolds=dict(n_distinct=int(u.murcko.nunique()),
                       n_distinct_linkergraphs=int(scaf_u.shape[0]),
                       absent=int((~scaf_u.scaffold_present).sum()),
                       absent_pct=round(100 * (~scaf_u.scaffold_present).mean(), 1),
                       linkers_with_absent=int((~u.scaffold_present).sum()),
                       linkers_with_absent_pct=round(100 * (~u.scaffold_present).mean(), 1)),
        regime=t.regime.value_counts().to_dict(),
        regime_unique=u.regime.value_counts().to_dict(),
        n_duplicate_files=int(len(t) - len(u)),
        duplicate_groups=int(sum(1 for v in Counter(t.canonical).values() if v > 1)),
    )
    t.to_csv(os.path.join(OUT, 'Table_S_per_linker_318.csv'), index=False)
    refc[['raw', 'can', 'cooh']].to_csv(os.path.join(OUT, 'CoreMOF2019_carboxylate_reference.csv'),
                                        index=False)
    with open(os.path.join(OUT, 'summary_318.json'), 'w') as f:
        json.dump(summ, f, indent=1, ensure_ascii=False)
    print(json.dumps(summ, indent=1, ensure_ascii=False))
    return t, u, summ


if __name__ == '__main__':
    main()
