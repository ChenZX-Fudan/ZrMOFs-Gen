# ZrMOF-Gen

Official repository for the automated pipeline "ZrMOF-GenAssemble: A workflow for generative design and assembly of zirconium-based metal-organic frameworks for carbon capture applications".

## Overview

This workflow is an enhanced version based on **GHP-MOFassemble** from the paper:  
**"GHP-MOFassemble: Diffusion modeling, high throughput screening, and molecular dynamics for rational discovery of novel metal-organic frameworks for carbon capture at scale"**  
Authors: Hyun Park, Xiaoli Yan, Ruijie Zhu & Eliu Huerta  
Our framework extends the original work with specific modifications for zirconium-based MOFs and includes additional features for multi-topology assembly and improved property prediction. This workflow integrates diffusion-based generative modeling, automated molecular assembly, and machine learning to enable high-throughput generation and screening of novel zirconium-based MOF structures. The framework combines DiffLinker-generated organic linkers with zirconium-based secondary building units (SBUs) to create diverse Zr-MOF structures with potential applications in carbon capture.

## Key Enhancements Over Original GHP-MOFassemble

1. **Zr-MOF Specialization**: Adapted for zirconium-based MOF generation
2. **Multi-Topology Assembly**: Added Tobacco-based assembly for diverse topologies

## Prerequisites

Required Python packages are listed in `requirements.txt`. Key dependencies include:
- RDKit (for molecular operations)
- PyMatGen (for structure handling)
- DiffLinker (for linker generation)
- CGCNN (for property prediction)
- Tobacco (for MOF assembly)

## Dataset

The workflow begins with high-performing ZrMOF structures from existing databases. Reference structures and their properties are provided in the `data/` directory.

## Workflow

The complete workflow consists of 12 sequential steps:

### Step 1: Fragmenting Linkers
High-performing ZrMOF structures are selected and their linkers are fragmented into molecular building blocks using RDKit's fragmentation algorithms.

### Step 2: Generating Molecular Fragment Conformers
Molecular fragments are converted to 3D conformers and saved in SDF format for subsequent processing.

### Step 3: Sampling New MOF Linkers with DiffLinker
DiffLinker, a diffusion-based generative model, samples novel organic linkers with varying molecular sizes (typically 5-10 atoms).

### Step 4: Converting to All-Atomistic Molecules
Generated linkers are converted to complete molecular structures with identification of dummy atoms for connection points.

### Step 5: Filtering Undesired Linkers
Linkers containing elements unsuitable for Zr-MOFs (S, P, I) are removed to ensure chemical compatibility.

### Step 6: Assembling fcu Zr-MOFs
First-stage assembly creates fcu (face-centered cubic) topology Zr-MOFs using zirconium-based nodes and generated linkers.

### Step 7a: Processing Linkers for Multi-Topology Assembly
Linkers are prepared and formatted for use with the Tobacco assembly tool.

### Step 7b: Assembling Multi-Topology Zr-MOFs with Tobacco
The Tobacco toolkit assembles diverse topologies (cat1, cat2, cat3) using processed linkers and zirconium nodes.

### Step 8: Quality Control
Generated structures are validated and filtered to remove those incompatible with standard computational tools.

### Step 9: Reformatting CIF Files
Crystal structure files are standardized and reformatted for consistency across downstream applications.

### Step 10: Preparing for Property Prediction
Features are extracted and formatted for machine learning model input.

### Step 11: Training Improved CGCNN Model
An enhanced Crystal Graph Convolutional Neural Network is trained to predict CO₂ adsorption properties.

### Step 12: Predicting CO₂ Adsorption Capacity
The trained model predicts CO₂ adsorption capacities for all generated Zr-MOF structures.

## Running the Workflow

Execute the complete workflow with:
```bash
bash generate_Zrmofs.sh
```

Or run individual steps as needed.

## Analysis

The `analysis/` directory holds the post-processing scripts that produce the statistics and SI figures of the paper. Each folder is self-contained: inputs are in its `data/`, published results and figures in its `output/`, and every path is resolved relative to the script itself (`HERE`), so the scripts can be run from any working directory. The scripts do not modify anything outside their own folder.

```
analysis/
├─ linker_sa_sc/     SAscore / SCscore of the 318 generated linkers (Figure S1)
├─ calibration/      two-segment calibration of the CGCNN predictions against the 215 GCMC isotherms
└─ linker_novelty/   Tanimoto similarity and Bemis-Murcko scaffold analysis vs CoreMOF2019 (Figure S2)
```

### linker_sa_sc — SAscore / SCscore

| Script | Purpose |
|---|---|
| `52_ligand_cooh.py` | 318 linker `xyz` → 3D molecule → neutral carboxylic acid SMILES (`ligand_cooh_smiles.csv`) |
| `53_score.py` | SAscore and SCscore for each linker (`ligand_sa_sc.csv`); uses `utils/sascorer.py` and `utils/scscorer.py` from the repository root (the two `.gz` weight files keep their original names) |
| `plot_fig_S1.py` | Figure S1 (SAscore–SCscore distribution), read from `318linkers_sa_sc.csv` (the published 318 × 19 table, byte-identical to the SA/SC output) and written to `figures/Fig_S1_SA_SC.*` |

`linker_318_list.txt` is the whitelist of the 318 linkers used in the paper; the repository's `linker_xyz/` contains 357 `xyz` files, so `52_ligand_cooh.py` filters by this list. `53_score.py` writes its `ligand_sa_sc.csv` next to the script, and `plot_fig_S1.py` falls back to it if `318linkers_sa_sc.csv` is absent. Open Babel is only needed for the 3 linkers where geometry-based perception fails.

### calibration — CGCNN vs GCMC

| Script | Purpose |
|---|---|
| `calibrate_215.py` | reads `data/co2_results_all215_merged.csv` (215 × 9, the 124 original GCMC structures + 39 + 52 added ones) and `data/ZrMOFs_all_05bar_23004.csv`; writes the 215-row tables, the calibrated library table and `calibration_215_summary.json` to `output/` |
| `twoseg_215_stats.py` | two-segment statistics (k, b0/b1/b2, leave-one-out/CV/bootstrap, prospective 124 → 91 check) from `output/co2_results_all215_calibrated.csv`; writes `calibration_215_twoseg_summary.json` |
| `sync_cgcnn_c_2seg.py` | appends the `CGCNN_c_2seg` / `CGCNN_corr_2seg` columns to the four `output/` tables (first run creates `*.bak_before_2seg` backups) |

`data/ZrMOFs_all_05bar_23004__corr_2seg.csv` is the final 23,004 × 11 analysis table (prefix + four calibration columns); `data/source_archive/` keeps the three original RASPA2 batches (`original124` / `added39` / `added52`) for provenance only — no script reads them. ⚠ `output/` holds the published snapshots: re-running `calibrate_215.py` rewrites its four CSVs and JSON in place, so back up `output/` first. `calibrate_215.py` writes `co2_results_all215.csv` with 8 columns (`RASPA`) whereas the published snapshot has 11 (`GCMC`, `void_fraction`, `CGCNN_c`); values are identical.

### linker_novelty — Tanimoto and Bemis-Murcko scaffolds

Both chemical-similarity analyses of the paper come from one script, `run_linker_novelty_318.py`:

| Quantity | Where |
|---|---|
| Tanimoto coefficient | `fp()` — Morgan fingerprint, r = 3, 2048 bits (r = 2 as control); `maxsim()` — max `DataStructs.BulkTanimotoSimilarity` over the reference set; also ±25 % heavy-atom size-matched and valence-relaxed ("loose") reference variants |
| Bemis-Murcko scaffold | `MurckoScaffold.MurckoScaffoldSmiles()` for the reference set (`ref_scaf`, `ls_scaf`) and for each generated linker; `scaffold_present` flags a scaffold that occurs in the reference set |
| Reference set | `build_reference()` / `neutralize_strict()` / `neutralize_loose()` / `components()`: MOFid linker SMILES of the 167 CoreMOF2019 Zr-MOFs → single components → carboxylates normalised to -COOH → ≥ 2 COOH |
| SNN, duplicates | `stats_318_261.py`: 318 files → 261 constitutionally distinct molecules, MOSES-style SNN (mean of per-molecule maxima), reference leave-one-out nearest-neighbour |
| SI summary table | `make_summary_table.py` → `Table_S_linker_similarity_summary_318.csv` (scaffold counts, length bins, SA/SC) |
| Figure S2 | `plot_fig.py` — nearest-neighbour Tanimoto distribution vs CoreMOF2019 self-nearest-neighbour |

`data/`: `ligand_cooh_smiles.csv` (318 SMILES) and `_regime_check.csv` (regime label per linker) from `SA_SC/`; `mofid_results_CoreMOF2019Zr.csv` (reference set) and `mofid_results_hMOF.csv` (hMOF linkers, only for the `exact_hMOF` sanity check); `ligand_sa_sc.csv` (for the two SA/SC rows of the summary table). `output/`: `Table_S_per_linker_318.csv` (318 rows: `murcko`, `sim_r3/r2`, `scaffold_present`, …), `CoreMOF2019_carboxylate_reference.csv`, `summary_318.json`, the summary table and Figure S2.

⚠ `run_linker_novelty_318.py` must be run with **RDKit 2022.03.5**, the version used for the published numbers. It reproduces `core: unique = 84, carboxylate = 61` and the published snapshots exactly; newer RDKit releases (e.g. 2026.03.6) sanitize 7 additional CoreMOF2019 SMILES (91 unique / 68 carboxylates), which shifts the core-self statistics (median 0.538 → 0.535, Q1 0.364 → 0.375, Q3 0.657 → 0.662). The other three scripts only read `output/` and are version-independent.

### Running the analysis

```bash
# calibration (numpy / scipy / pandas only)
python analysis/calibration/calibrate_215.py
python analysis/calibration/twoseg_215_stats.py
python analysis/calibration/sync_cgcnn_c_2seg.py

# SA / SC scores and Figure S1 (RDKit; Open Babel optional)
python analysis/linker_sa_sc/52_ligand_cooh.py
python analysis/linker_sa_sc/53_score.py
python analysis/linker_sa_sc/plot_fig_S1.py

# Tanimoto / Bemis-Murcko scaffolds and Figure S2 (RDKit 2022.03.5)
python analysis/linker_novelty/run_linker_novelty_318.py
python analysis/linker_novelty/stats_318_261.py
python analysis/linker_novelty/make_summary_table.py
python analysis/linker_novelty/plot_fig.py
```

Optional environment overrides: `ZRMOFS_GEN_LINKER` (xyz directory), `ZRMOFS_GEN_SA_SC_OUT` (SA/SC output directory), `ZRMOFS_GEN_SA_SC_CSV` (Figure S1 input), `ZRMOFS_GEN_UTILS` (`utils/` location), `OBABEL_EXE` (Open Babel executable), `ZRMOFS_GEN_NOVELTY_DATA` / `ZRMOFS_GEN_NOVELTY_OUT` (`linker_novelty/` input/output directories). All three analyses need `pandas`, `numpy` and (for `calibration/`) `scipy`; `linker_sa_sc/` and `linker_novelty/` additionally need RDKit — see `requirements.txt`.

## Output

The pipeline generates:
- Novel Zr-MOF structures in multiple topologies
- Predicted CO₂ adsorption capacities
- Quality metrics and validation results
- Trained machine learning models

## Example High-Performing Structures

Predicted high-performing Zr-MOF structures with optimal CO₂ adsorption properties will be available in the `high_performing_ZrMOF_cifs/` directory upon successful pipeline execution.

## Citation

If you use this workflow in your research, please cite:
1. **Original GHP-MOFassemble work**:  
   Park, H., Yan, X., Zhu, R., & Huerta, E. (Year). GHP-MOFassemble: 
2. **Our upcoming publication**:  
   : 

## License

This computational framework is based on GHP-MOFassemble and is released under the CC BY 4.0 License.
