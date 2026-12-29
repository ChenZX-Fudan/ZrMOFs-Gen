"""Build the full carboxylic-acid ligand for every screened linker.

Each At connection point marks the bond to a Zr6 node; in the real ligand it
is a carboxylate that binds the node. Here it becomes -COOH at the same
attachment atom, giving the neutral polyacid a chemist would have to make.
A ligand that already carries a carboxyl group therefore ends up with three
or more, which is correct and is recorded in the n_cooh column.

Route 1 (geometric): saturate At with H, assign bond orders with xyz2mol,
then graft -COOH onto the attachment atom.
Route 2 (fallback): Open Babel xyz -> SMILES, drop At, graft -COOH.

Outputs (written next to this script):
  ligand_cooh_smiles.csv, ligand_cooh_3d.sdf, ligand_cooh_build.json
Needs rdkit >= 2022.09 -> default python.
"""
import os, glob, math, json, csv, subprocess, shutil
from pathlib import Path
from collections import Counter
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDetermineBonds, AllChem

RDLogger.DisableLog('rdApp.*')

HERE = Path(__file__).resolve().parent                 # analysis/linker_sa_sc
ROOT = HERE.parent.parent                             # repository root
OUT = Path(os.environ.get("ZRMOFS_GEN_SA_SC_OUT", HERE))
LINKER = Path(os.environ.get(
    "ZRMOFS_GEN_LINKER",
    HERE / "linker_318" if (HERE / "linker_318").is_dir() else ROOT / "linker_xyz"))
# Open Babel is only needed for the 3 linkers that fail the geometric route.
# Set OBABEL_EXE (or put obabel on PATH); the two common local locations are
# probed as a convenience and are simply absent on other machines.
_OBABEL_CANDIDATES = [
    Path(r"C:\ProgramData\Anaconda3\envs\hof_qa\Library\bin\obabel.exe"),
    ROOT / "tools" / "obabel.exe",
]
OBABEL = (os.environ.get("OBABEL_EXE") or shutil.which("obabel")
          or next((str(p) for p in _OBABEL_CANDIDATES if p.exists()), None))

# Keep the published 318-linker scope even if the linker folder has more xyz files.
KEEP = None
_list = HERE / "linker_318_list.txt"
if _list.exists():
    KEEP = {x.strip() for x in _list.read_text(encoding="utf-8").splitlines() if x.strip()}

COOHSMARTS = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
OUT.mkdir(parents=True, exist_ok=True)
if not LINKER.is_dir():
    raise SystemExit("linker xyz folder not found: %s (set ZRMOFS_GEN_LINKER)" % LINKER)


def read_xyz(p):
    L = open(p).read().splitlines()
    n = int(L[0].split()[0])
    return [[q[0], float(q[1]), float(q[2]), float(q[3])]
            for l in L[2:2 + n] if len(q := l.split()) >= 4]


def d3(a, b):
    return math.sqrt(sum((a[i + 1] - b[i + 1]) ** 2 for i in range(3)))


def graft(rw, x):
    rw.GetAtomWithIdx(x).SetNoImplicit(True)
    c = rw.AddAtom(Chem.Atom(6))
    o1 = rw.AddAtom(Chem.Atom(8))
    o2 = rw.AddAtom(Chem.Atom(8))
    hh = rw.AddAtom(Chem.Atom(1))
    rw.AddBond(x, c, Chem.BondType.SINGLE)
    rw.AddBond(c, o1, Chem.BondType.DOUBLE)
    rw.AddBond(c, o2, Chem.BondType.SINGLE)
    rw.AddBond(o2, hh, Chem.BondType.SINGLE)


def finish(mol, n_new):
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:
        return None, "sanitize_" + type(e).__name__
    n = len(mol.GetSubstructMatches(COOHSMARTS))
    if n < n_new:
        return None, "nCOOH_%d" % n
    return Chem.RemoveHs(mol), "ok"


def build_geo(path):
    atoms = read_xyz(path)
    heavy = [a for a in atoms if a[0] != "At"]
    hpos, attach = [], []
    for at in [a for a in atoms if a[0] == "At"]:
        k = min(range(len(heavy)), key=lambda i: d3(at, heavy[i]))
        near, d = heavy[k], d3(at, heavy[k])
        u = [(near[i + 1] - at[i + 1]) / d for i in range(3)]
        hpos.append(["H", near[1] + 1.09 * u[0], near[2] + 1.09 * u[1],
                     near[3] + 1.09 * u[2]])
        attach.append(k)
    allat = heavy + hpos
    blk = "\n".join([str(len(allat)), ""] +
                    ["%s %.6f %.6f %.6f" % tuple(a) for a in allat]) + "\n"
    try:
        m = Chem.MolFromXYZBlock(blk)
        rdDetermineBonds.DetermineBonds(m, charge=0)
        Chem.SanitizeMol(m)
    except Exception as e:
        return None, "skeleton_" + type(e).__name__
    rw = Chem.RWMol(m)
    n0 = len(heavy)
    for k in sorted(range(len(hpos)), reverse=True):
        rw.RemoveAtom(n0 + k)
    for x in attach:
        graft(rw, x)
    return finish(rw.GetMol(), len(attach))


def build_obabel(path):
    if not OBABEL:
        return None, "obabel_unavailable"
    r = subprocess.run([OBABEL, "-ixyz", str(path), "-osmi"],
                       capture_output=True, text=True)
    smi = None
    for line in r.stdout.splitlines():
        line = line.strip()
        if line and "molecule converted" not in line:
            smi = line.split("\t")[0].strip()
            break
    if not smi:
        return None, "obabel_empty"
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, "obabel_unparsable"
    ats = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "At"]
    if not ats:
        return None, "obabel_no_At"
    attach = []
    for i in ats:
        nb = [n.GetIdx() for n in m.GetAtomWithIdx(i).GetNeighbors()]
        if len(nb) != 1:
            return None, "obabel_At_degree_%d" % len(nb)
        attach.append(nb[0])
    rw = Chem.RWMol(Chem.Mol(m))
    for i in sorted(ats, reverse=True):
        rw.RemoveAtom(i)
    for x in attach:
        graft(rw, x - sum(1 for a in ats if a < x))   # reindex after deletions
    return finish(rw.GetMol(), len(attach))


rows, st, route_c = [], Counter(), Counter()
files = sorted(LINKER.glob("*.xyz"))
if KEEP:
    missing = KEEP - {p.name for p in files}
    files = [p for p in files if p.name in KEEP]
    if missing:
        print("warning: %d listed linkers missing from %s" % (len(missing), LINKER))
if not files:
    raise SystemExit("no xyz files in %s" % LINKER)
print("linker folder: %s   n_xyz: %d" % (LINKER, len(files)))
for f in files:
    name = f.name
    mol, s = build_geo(f)
    route = "geo"
    if mol is None:
        s_geo = s
        mol, s = build_obabel(f)
        route = "obabel"
        if mol is None:
            s = s_geo + " / " + s
    st[s.split(":")[0]] += 1
    route_c[route if mol is not None else "failed"] += 1
    rows.append(dict(
        file=name, status=s, route=route if mol is not None else "failed",
        smiles=Chem.MolToSmiles(mol) if mol is not None else None,
        n_cooh=len(mol.GetSubstructMatches(COOHSMARTS)) if mol is not None else None,
        n_atoms=mol.GetNumAtoms() if mol is not None else None,
        heavy_atoms=mol.GetNumHeavyAtoms() if mol is not None else None,
    ))

with open(os.path.join(OUT, "ligand_cooh_smiles.csv"), "w", newline="",
          encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

writer = Chem.SDWriter(os.path.join(OUT, "ligand_cooh_3d.sdf"))
n3d = 0
for r in rows:
    if not r["smiles"]:
        continue
    mh = Chem.AddHs(Chem.MolFromSmiles(r["smiles"]))
    if AllChem.EmbedMolecule(mh, randomSeed=0xf00d) != 0:
        if AllChem.EmbedMolecule(mh, randomSeed=0xf00d, useRandomCoords=True) != 0:
            continue
    try:
        AllChem.MMFFOptimizeMolecule(mh, maxIters=500)
    except Exception:
        pass
    mh.SetProp("_Name", r["file"].replace(".xyz", ""))
    mh.SetProp("SMILES", r["smiles"])
    writer.write(mh)
    n3d += 1
writer.close()

diag = dict(n_input=len(rows), status=dict(st), route=dict(route_c),
            n_smiles=sum(1 for r in rows if r["smiles"]), n_3d=n3d,
            n_unique_smiles=len(set(r["smiles"] for r in rows if r["smiles"])),
            cooh_counts=dict(Counter(r["n_cooh"] for r in rows if r["n_cooh"])))
json.dump(diag, open(os.path.join(OUT, "ligand_cooh_build.json"), "w"),
          indent=2, ensure_ascii=False)
print(json.dumps(diag, indent=2, ensure_ascii=False))
print("\nfailures:")
for r in rows:
    if not r["smiles"]:
        print("  ", r["file"], r["status"])
