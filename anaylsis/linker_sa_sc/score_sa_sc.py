"""Step 2: SAscore and SCscore of the 318 dicarboxylic-acid ligands.

Scored on the neutral, hydrogen-suppressed ligand. Both descriptors take the
deprotonated-free graph only; neither needs 3D information.

Run with the environment of the original program (rdkit 2022.03.5) so the
numbers stay comparable with earlier results:
  <hof_qa python> 53_score.py   (rdkit 2022.03.5)
"""
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors, Descriptors

RDLogger.DisableLog('rdApp.*')

HERE = Path(__file__).resolve().parent                 # analysis/linker_sa_sc
ROOT = HERE.parent.parent                             # repository root
OUT = Path(os.environ.get("ZRMOFS_GEN_SA_SC_OUT", HERE))
UTILS = Path(os.environ.get("ZRMOFS_GEN_UTILS", ROOT / "utils"))
if not (UTILS / "sascorer.py").exists():
    raise SystemExit("utils folder not found: %s (set ZRMOFS_GEN_UTILS)" % UTILS)
sys.path.insert(0, str(UTILS))
import sascorer
import scscorer

sascorer.readFragmentScores(str(UTILS / "fpscores"))
SC = scscorer.SCScorer().restore(
    str(UTILS / "scscore_1024uint8_model.ckpt-10654.as_numpy.json.gz"))

df = pd.read_csv(os.path.join(OUT, "ligand_cooh_smiles.csv"))
print("rows:", len(df))

recs = []
for _, r in df.iterrows():
    m = Chem.MolFromSmiles(r["smiles"]) if isinstance(r["smiles"], str) else None
    rec = dict(file=r["file"], route=r["route"], smiles=r["smiles"],
               n_cooh=r["n_cooh"])
    if m is None:
        rec.update(sa_score=np.nan, sc_score=np.nan, status="parse_fail")
        recs.append(rec)
        continue
    try:
        sa = float(sascorer.calculateScore(m))
    except Exception:
        sa = np.nan
    try:
        _, sc = SC.get_score_from_smi(r["smiles"])
        sc = float(sc)
    except Exception:
        sc = np.nan
    rec.update(
        sa_score=sa, sc_score=sc,
        status="ok" if not (np.isnan(sa) or np.isnan(sc)) else "score_fail",
        formula=rdMolDescriptors.CalcMolFormula(m),
        mw=Descriptors.MolWt(m),
        heavy_atoms=m.GetNumHeavyAtoms(),
        rings=rdMolDescriptors.CalcNumRings(m),
        aromatic_rings=rdMolDescriptors.CalcNumAromaticRings(m),
        rotatable=rdMolDescriptors.CalcNumRotatableBonds(m),
        hbd=rdMolDescriptors.CalcNumHBD(m), hba=rdMolDescriptors.CalcNumHBA(m),
        n_N=sum(1 for a in m.GetAtoms() if a.GetSymbol() == "N"),
        n_S=sum(1 for a in m.GetAtoms() if a.GetSymbol() == "S"),
        n_hal=sum(1 for a in m.GetAtoms() if a.GetSymbol() in ("F", "Cl", "Br", "I")),
        n_H=sum(1 for a in m.GetAtoms() if a.GetSymbol() == "H"),
    )
    recs.append(rec)

out = pd.DataFrame(recs)
out.to_csv(os.path.join(OUT, "ligand_sa_sc.csv"), index=False)

ok = out[out.status == "ok"].copy()
uniq = ok.drop_duplicates("smiles")

q = lambda s: dict(n=int(s.count()), mean=round(float(s.mean()), 3),
                   sd=round(float(s.std()), 3),
                   median=round(float(s.median()), 3),
                   p05=round(float(s.quantile(.05)), 3),
                   p25=round(float(s.quantile(.25)), 3),
                   p75=round(float(s.quantile(.75)), 3),
                   p95=round(float(s.quantile(.95)), 3),
                   min=round(float(s.min()), 3), max=round(float(s.max()), 3))

S = {"all_318": {"n": len(ok), "sa": q(ok.sa_score), "sc": q(ok.sc_score)},
     "unique_%d" % len(uniq): {"n": len(uniq), "sa": q(uniq.sa_score),
                               "sc": q(uniq.sc_score)}}

for lab, sub in [("dicarboxylic (2 COOH)", ok[ok.n_cooh == 2]),
                 ("tricarboxylic (3 COOH)", ok[ok.n_cooh == 3]),
                 ("halogenated", ok[ok.n_hal > 0]),
                 ("N-heterocycle", ok[ok.n_N > 0]),
                 ("S-containing", ok[ok.n_S > 0]),
                 ("no heteroatom", ok[(ok.n_N == 0) & (ok.n_S == 0) & (ok.n_hal == 0)])]:
    if len(sub):
        S[lab] = {"n": len(sub), "sa": q(sub.sa_score), "sc": q(sub.sc_score)}

for lo, hi, lab in [(12, 18, "heavy 12-18"), (19, 24, "heavy 19-24"),
                    (25, 30, "heavy 25-30"), (31, 60, "heavy 31+")]:
    sub = ok[(ok.heavy_atoms >= lo) & (ok.heavy_atoms <= hi)]
    if len(sub):
        S[lab] = {"n": len(sub), "sa": q(sub.sa_score), "sc": q(sub.sc_score)}

corr = ok[["sa_score", "sc_score", "heavy_atoms", "rings", "rotatable"]].corr()
S["correlations"] = {k: {kk: round(float(v), 3) for kk, v in row.items()}
                     for k, row in corr.to_dict().items()}
json.dump(S, open(os.path.join(OUT, "ligand_sa_sc_summary.json"), "w"),
          indent=2, ensure_ascii=False)

print("\n=== SA / SC (n = %d, unique %d) ===" % (len(ok), len(uniq)))
for k in ["all_318"] + [x for x in S if x.startswith("unique_")]:
    print("%-14s SA %.2f +/- %.2f (med %.2f, %.2f-%.2f)  SC %.2f +/- %.2f (med %.2f, %.2f-%.2f)"
          % (k, S[k]["sa"]["mean"], S[k]["sa"]["sd"], S[k]["sa"]["median"],
             S[k]["sa"]["min"], S[k]["sa"]["max"],
             S[k]["sc"]["mean"], S[k]["sc"]["sd"], S[k]["sc"]["median"],
             S[k]["sc"]["min"], S[k]["sc"]["max"]))
print("\nSA < 4: %d/%d (%.1f%%)   SA < 5: %d/%d (%.1f%%)" %
      ((ok.sa_score < 4).sum(), len(ok), 100 * (ok.sa_score < 4).mean(),
       (ok.sa_score < 5).sum(), len(ok), 100 * (ok.sa_score < 5).mean()))
print("Pearson SA-SC r = %.3f" % ok.sa_score.corr(ok.sc_score))
print("Spearman SA-SC rho = %.3f" % ok.sa_score.corr(ok.sc_score, method="spearman"))
