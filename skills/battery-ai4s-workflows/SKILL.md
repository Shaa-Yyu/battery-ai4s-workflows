---
name: battery-ai4s-workflows
description: >-
  End-to-end multi-software workflow orchestrator for solid-state lithium
  battery and computational chemistry projects, connecting GPU MLIPs
  (MACE-OFF23/MACE-MP-0/CHGNet), ORCA 7.0.0, Gaussian 09/16, VESTA, Origin,
  Blender, and MATLAB via portable Python pipelines. Use whenever the user asks
  for a multi-tool workflow (MLIP pre-opt -> ORCA 7 -> VESTA/Origin/Blender,
  solid electrolyte MD diffusion + 3D Li+ channel map + Arrhenius plot,
  active-learning DFT->MACE fine-tuning, reaction TS/NEB barrier + PES plot,
  or checking health of the scientific software stack).
---

# Battery & AI4S Multi-Software Workflow Orchestrator

Unified workflow hub chaining GPU MLIPs, quantum chemistry (ORCA 7.0 / Gaussian), and visualization/plotting tools (VESTA, Origin, Blender, MATLAB) into standardized, reproducible project directories (`01_mlip/`, `02_qc/`, `03_viz_vesta/`, `04_plots_origin/`, `05_render_blender/`, `REPORT.md`).

## Environment Configuration

Configure these environment variables once (all scripts auto-detect PATH fallbacks too):
- `AI4S_ROOT` — Optional MLIP virtual environment root (redirects PyTorch/MACE caches under `<AI4S_ROOT>/cache`).
- `ORCA_DIR` — Directory containing `orca` / `orca.exe` and `orca_mapspc` / `orca_2json` / `orca_2mkl`.
- `GAUSS_EXEDIR` / `GAUSS_SCRDIR` — Optional Gaussian 09/16 installation & scratch directories.
- `AI4S_DELIVER_ROOT` — Optional default root folder for workflow deliverables when `--outdir` is omitted (defaults to `./projects/<name>`).

## Pipeline Decision Table

| User Intent | Pipeline Script (`workflows/`) | Software Chain |
|---|---|---|
| Check local scientific stack | `doctor_workflows.py` | MLIP + ORCA 7 + Gaussian + VESTA + Origin + Blender + MATLAB |
| Li⁺/salt/polymer solvation opt, binding energy, `.cube`, IR/NMR | **`wf1_solvation_orca_viz.py`** | MLIP → ORCA 7.0 → VESTA (`.cube`) + Origin (IR `.csv`) + MATLAB (`.json`) + Blender (`.xyz`) |
| Solid electrolyte relax, multi-T MD, MSD, $D(T)$, $E_a$, $\sigma_{300\text{K}}$, 3D Li⁺ channel | **`wf2_electrolyte_md_diffusion.py`** | VESTA/pymatgen → CHGNet/MACE-MP-0 GPU → VESTA (`*_prob_density.vasp`) + Origin (`arrhenius.csv`, `msd_*.csv`) |
| Sample MD frames → DFT Force/EnGrad labels → fine-tune custom MACE | **`wf3_active_learning_mace.py`** | MLIP → ORCA 7 `EnGrad` / Gaussian `Force` → `.extxyz` → `mace_run_train` GPU → Origin (`parity.csv`) |
| Electrolyte/interface decomposition TS, NEB-TS, IRC & barrier profile | **`wf4_reaction_ts_barrier.py`** | MLIP → ORCA 7 `NEB-TS`/`OptTS`+`Freq`+`IRC` → Origin (`pes_profile.csv`) + VESTA/Blender |

## Standard Verification Rules

- **Non-Intrusive GUI Policy**: Pipelines write clean data deliverables and exact visualization commands by default; only pass `--open-vesta` or trigger GUI plotting when explicitly requested.
- **Post-Run Checks**:
  - Inspect `<outdir>/REPORT.md` and `<outdir>/wf*_summary.json`.
  - WF1/WF4: confirm `normal_termination == true` and expected `imaginary_freq_count` (`0` for minima, `1` for TS).
  - WF2: confirm positive `D_cm2_s`, physically reasonable `Ea_ev`, and non-empty `*_prob_density.vasp`.
  - WF3: confirm `labeled_frames > 0` and finite `REF_energy` / `REF_forces` in `*_dataset.extxyz`.

See [references/workflow_catalog.md](./references/workflow_catalog.md) for full CLI flags and downstream handoffs.
