<div align="center">

# Battery AI4S Multi-Software Workflows

**End-to-end solid-state lithium battery & computational chemistry pipelines orchestrating GPU MLIPs (`MACE-OFF23` / `MACE-MP-0` / `CHGNet`), `ORCA 7.0`, `Gaussian 09/16`, `VESTA`, `Origin`, `Blender`, and `MATLAB` — bundled with an AI Agent Skill.**

English | [简体中文](./README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![MLIP](https://img.shields.io/badge/MLIP-MACE%20%7C%20CHGNet-00A86B.svg)](https://github.com/ACEsuit/mace)
[![ORCA 7](https://img.shields.io/badge/QC-ORCA%207.0%20%7C%20Gaussian-1076B2.svg)](https://orcaforum.kofo.mpg.de)

</div>

---

> **Branches**:
> - **`main`** *(current)*: Default Windows-native & cross-platform workflow suite.
> - **[`linux`](https://github.com/Shaa-Yyu/battery-ai4s-workflows/tree/linux)**: Dedicated **Windows Host + Linux VM / WSL2 Hybrid** edition — run GPU `AI4S-MLIP` (with `cuequivariance`) & Linux `ORCA 7.0` (`OpenMPI 4.1.8`) inside WSL2/Linux VM while visualizing deliverables on the Windows host (VESTA / Origin / Blender). Includes `.gitattributes`, `LD_LIBRARY_PATH` auto-injection, `run_*_finetune.sh`, `workflows/check_hybrid_env.sh`, and `docs/WSL2_HYBRID_SETUP.md` *(not intended for standalone Linux HPC/SLURM clusters)*.
>   ```bash
>   git clone -b linux https://github.com/Shaa-Yyu/battery-ai4s-workflows.git
>   ```

## Architecture Overview

Modern solid-state battery research spans **two scales** (molecular solvation/decomposition + periodic crystal/ion transport) and **seven specialized tools**. This repository wires them into **4 reproducible, single-command pipelines** plus a **7-tool stack doctor** and an **AI Agent Orchestrator Skill**.

```mermaid
flowchart LR
    U["Natural Language / CLI<br/>SMILES · .xyz · .cif · POSCAR"] --> WF1["WF1: Solvation & Spectroscopy<br/>MLIP -> ORCA 7 (r²SCAN-3c / DLPNO / NMR)"]
    U --> WF2["WF2: Solid Electrolyte MD<br/>Supercell -> CHGNet/MACE NVT MD"]
    U --> WF3["WF3: Active-Learning MACE<br/>MD Sample -> ORCA EnGrad / G09 Force"]
    U --> WF4["WF4: Reaction TS & Barrier<br/>MACE -> ORCA 7 NEB-TS / OptTS + IRC"]

    WF1 --> V["03_viz_vesta/<br/>.cube · .cif · .xyz · CHGCAR"]
    WF2 --> V
    WF4 --> V

    WF1 --> O["04_plots_origin/<br/>IR · MSD · Arrhenius · Parity · PES (.csv)"]
    WF2 --> O
    WF3 --> O
    WF4 --> O

    WF3 -->|"mace_run_train (8 GB GPU safe)"| FT["Fine-Tuned .model"]
    FT -.-> WF1
    FT -.-> WF2

    V --> B["05_render_blender/ + REPORT.md<br/>Publication Figures & Summary"]
    O --> B
```

### AI4S Computational Chemistry Skill Suite (by Shaa-Yyu)

| Repository | Scope |
|---|---|
| **[battery-ai4s-workflows](https://github.com/Shaa-Yyu/battery-ai4s-workflows)** *(this repo)* | End-to-end 7-tool workflow orchestrator (`WF1–WF4` + stack doctor + orchestrator Skill) |
| **[ai4s-mlip-g09-skill](https://github.com/Shaa-Yyu/ai4s-mlip-g09-skill)** | Deep 4-mode GPU MLIP × Gaussian 09W/16 bridge (`External=MACE`, conformer screening, Force→extxyz) |
| **[orca-7-skill](https://github.com/Shaa-Yyu/orca-7-skill)** | Dedicated 64-bit ORCA 7.0.0 Skill (`SURFF`/`GOAT`/`SOLVATOR`, MS-MPI runner, log parser, `.engrad`→`.extxyz`) |

---

## 4 Production Pipelines

| Pipeline | Software Chain | Key Automated Deliverables |
|---|---|---|
| **`doctor_workflows.py`** | All 7 tools | Instant health check for Python MLIP (CUDA/MACE/CHGNet/ASE/pymatgen/RDKit), ORCA 7 + MPI, Gaussian, VESTA, Origin, Blender, MATLAB |
| **`wf1_solvation_orca_viz.py`** | MLIP → ORCA 7.0 → VESTA + Origin + Blender + MATLAB | GPU pre-opt → 4-core `r²SCAN-3c Opt Freq` (+ optional `CPCM`, `DLPNO-CCSD(T) TightPNO/2026`, `NMR`) → native `%plots` `.cube` (density/HOMO/LUMO), `orca_mapspc` IR `.csv`/`.dat`, `orca_2json` `.json`, `orca_2mkl` `.molden.input`, `Li⁺` coordination table & `REPORT.md` |
| **`wf2_electrolyte_md_diffusion.py`** | VESTA/pymatgen → CHGNet/MACE GPU → VESTA + Origin | P1 supercell relax + multi-T NVT MD → unwrapped `Li⁺` MSD(t), diffusion $D(T)$, Arrhenius $E_a$ & $\sigma_{300\text{K}}$ (`.csv` for Origin) + **3D `Li⁺` probability density CHGCAR** (`*_prob_density.vasp` for VESTA isosurfaces) |
| **`wf3_active_learning_mace.py`** | MLIP → ORCA 7 `EnGrad` / G09 `Force` → `mace_run_train` → Origin | Trajectory frame sampling → batch DFT energy/force labeling → `REF_energy`/`REF_forces` `.extxyz` (train/valid split) → 8 GB VRAM safe fine-tuning script + validation `parity.csv` |
| **`wf4_reaction_ts_barrier.py`** | MLIP → ORCA 7 `NEB-TS`/`OptTS`+`Freq`+`IRC` → VESTA + Origin | GPU endpoint pre-opt → ORCA 7 `NEB-TS` / `OptTS` + frequency & optional `IRC` → activation barrier $\Delta G^\ddagger$ & $\Delta G_r$ + `pes_profile.csv` |

---

## Standardized Project Output Layout

Every pipeline automatically creates a clean, reproducible project tree (under `--outdir`, `$AI4S_DELIVER_ROOT/<name>/`, or `./projects/<name>/`):

```text
<project_dir>/
├── REPORT.md             # Structured summary table & ready-to-run visualization commands
├── wf*_summary.json      # Machine-readable metrics for tables & downstream automation
├── 01_mlip/              # GPU relaxed structures, MD .traj, fine-tuning .extxyz & scripts
├── 02_qc/                # ORCA 7 / Gaussian .inp/.gjf, .out/.log, .gbw, .engrad, .json, .molden.input
├── 03_viz_vesta/         # VESTA-ready .cif, .xyz, density/HOMO/LUMO .cube, 3D Li+ *_prob_density.vasp
├── 04_plots_origin/      # Origin/Matplotlib-ready .csv & .dat (IR, MSD, Arrhenius, Parity, PES)
└── 05_render_blender/    # Clean .cif / .xyz structures ready for 4K Cycles rendering
```

---

## Installation & Quick Start

### 1. Environment Variables
```powershell
# Windows PowerShell example (Linux/macOS use `export`)
$env:AI4S_ROOT         = "path\to\AI4S-MLIP"          # Optional: cache redirection
$env:ORCA_DIR          = "path\to\ORCA"               # Directory containing orca.exe / orca
$env:GAUSS_EXEDIR      = "path\to\G09W"               # Optional: Gaussian 09/16
$env:AI4S_DELIVER_ROOT = "path\to\ComputationalChem"  # Optional: default deliverable root
```

### 2. Install as an AI Agent Skill (Optional)
Copy `skills/battery-ai4s-workflows/` into `%USERPROFILE%\.gemini\config\skills\` (Windows) or `~/.gemini/config/skills/` (Linux/macOS).

### 3. Run Stack Health Check & Pipelines
```powershell
# 0) Check installed tools
python workflows/doctor_workflows.py

# 1) WF1: Li+ solvation Opt+Freq -> VESTA cubes + Origin IR + MATLAB JSON
python workflows/wf1_solvation_orca_viz.py `
  --input li_ec4.xyz --name li_ec4 --charge 1 --mult 1 `
  --method "r2SCAN-3c" --opt-freq --export-cubes --export-ir --export-json

# 2) WF2: Solid-state electrolyte relax + multi-T MD -> 3D Li+ channel + Arrhenius CSV
python workflows/wf2_electrolyte_md_diffusion.py `
  --input LLZO.cif --name llzo --model chgnet --supercell 2 2 2 `
  --temps 600 750 900 --steps 2000

# 3) WF3: MD frames -> ORCA 7 EnGrad labeling -> MACE fine-tuning .extxyz
python workflows/wf3_active_learning_mace.py `
  --input md_900K.traj --name llzo_al --n-frames 30 --qc orca --method "r2SCAN-3c"

# 4) WF4: Reaction TS & energy barrier profile
python workflows/wf4_reaction_ts_barrier.py `
  --reactant r.xyz --product p.xyz --name ec_decomp --method "r2SCAN-3c" --nimages 8
```

---

## License & Third-Party Notice

- Licensed under the **[MIT License](./LICENSE)**.
- Third-party software (**ORCA 7.0**, **Gaussian**, **VESTA**, **Origin**, **Blender**, **MATLAB**) and pretrained model weights (**MACE-OFF23** ASL, **MACE-MP-0** MIT, **CHGNet** BSD-3) are not bundled and remain governed by their respective licenses.
