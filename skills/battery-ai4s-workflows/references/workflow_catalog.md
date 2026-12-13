# Workflow CLI Catalog & Downstream Handoffs

> **Default output directory**: Omit `--outdir` to deliver under `$AI4S_DELIVER_ROOT/<name>/` (or `./projects/<name>/` if unset).

## 0. Health Check (`doctor_workflows.py`)
```bash
python workflows/doctor_workflows.py
```

## 1. WF1 — Solvation, Binding Energy & Spectroscopy (`wf1_solvation_orca_viz.py`)
```bash
python workflows/wf1_solvation_orca_viz.py \
  --input li_ec4.xyz --name li_ec4 --charge 1 --mult 1 \
  --model auto --method "r2SCAN-3c" --solvent THF \
  --opt-freq --dlpno-sp --export-cubes --export-ir --export-json --export-molden
```
- **VESTA**: Open `03_viz_vesta/*.cube` (`Objects -> Properties -> Isosurfaces`).
- **Origin / Matplotlib**: Plot `04_plots_origin/*_ir_spectrum.csv`.
- **Blender**: Render `05_render_blender/*_final.xyz`.

## 2. WF2 — Solid-State Electrolyte MD & 3D Li+ Channel (`wf2_electrolyte_md_diffusion.py`)
```bash
python workflows/wf2_electrolyte_md_diffusion.py \
  --input LLZO.cif --name llzo --model chgnet --supercell 2 2 2 --relax-cell \
  --temps 600 750 900 --steps 2500 --dt-fs 2.0 --species Li
```
- **VESTA**: Open `03_viz_vesta/llzo_li_prob_density.vasp` for 3D Li⁺ conduction channels; open `llzo_relaxed.cif` for simulated XRD (`Utilities -> Powder Diffraction Pattern`).
- **Origin**: Plot `04_plots_origin/llzo_arrhenius.csv` and `llzo_msd_*K.csv`.

## 3. WF3 — Active-Learning DFT → MACE Fine-Tuning (`wf3_active_learning_mace.py`)
```bash
python workflows/wf3_active_learning_mace.py \
  --input md_900K.traj --name llzo_al --n-frames 40 \
  --qc orca --method "r2SCAN-3c" --charge 0 --mult 1 \
  --foundation mace-mp-small --epochs 80 --batch-size 4 --run-train
```
- Switch `--qc g09 --method "B3LYP/6-31G(d) em=gd3bj"` to label with Gaussian 09/16 `Force`.

## 4. WF4 — Reaction TS, NEB-TS & Energy Barrier (`wf4_reaction_ts_barrier.py`)
```bash
python workflows/wf4_reaction_ts_barrier.py \
  --reactant reactant.xyz --product product.xyz --name ec_ring_open \
  --charge 0 --mult 1 --method "r2SCAN-3c" --solvent Acetonitrile --nimages 8 --irc
```
- **Origin**: Plot reaction energy profile from `04_plots_origin/*_pes_profile.csv`.
