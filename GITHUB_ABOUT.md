# GitHub 仓库简介与发布文案（battery-ai4s-workflows）

## 1. 推荐仓库名
`battery-ai4s-workflows`

## 2. GitHub About / Description
- **English (Recommended)**:
  > End-to-end solid-state lithium battery & AI4S computational workflows orchestrating MLIPs (MACE/CHGNet), ORCA 7, Gaussian, VESTA, Origin, Blender & MATLAB — with an Antigravity Agent Skill.
- **中文版**:
  > 面向固态锂电池与 AI4S 计算化学的端到端多软件工作流中心与 Agent Skill：串联 GPU 机器学习势（MACE/CHGNet）、ORCA 7.0、Gaussian、VESTA、Origin、Blender 与 MATLAB，涵盖配位精算、电解质 MD 扩散与 3D Li⁺ 通道、主动学习微调与反应过渡态。

## 3. GitHub Topics
`solid-state-battery` `lithium-battery` `mlip` `mace` `chgnet` `orca7` `gaussian` `vesta` `computational-chemistry` `ai4s` `ase` `agent-skill` `antigravity`

## 4. Release v1.0.0 发布说明

### English
**`battery-ai4s-workflows v1.0.0` — Initial Public Release**
- 4 end-to-end solid-state battery & computational chemistry workflows (`workflows/`):
  - **WF1 (`wf1_solvation_orca_viz.py`)**: GPU MLIP pre-opt → ORCA 7.0 `r²SCAN-3c`/`DLPNO-CCSD(T)`/`NMR` → native `%plots` `.cube` (density/HOMO/LUMO), `orca_mapspc` IR `.csv`/`.dat`, `orca_2json`, `orca_2mkl`, and `REPORT.md`.
  - **WF2 (`wf2_electrolyte_md_diffusion.py`)**: Supercell relaxation + multi-T NVT MD (CHGNet / MACE) → unwrapped `Li⁺` MSD(t), diffusion $D(T)$, Arrhenius $E_a$ & $\sigma_{300\text{K}}$ CSV + 3D `Li⁺` probability density CHGCAR (`*_prob_density.vasp`) for VESTA.
  - **WF3 (`wf3_active_learning_mace.py`)**: Trajectory sampling → ORCA 7 `EnGrad` or Gaussian `Force` batch labeling → `.extxyz` (`REF_energy`/`REF_forces`) → 8 GB VRAM safe `mace_run_train` script + parity CSV.
  - **WF4 (`wf4_reaction_ts_barrier.py`)**: GPU endpoint pre-opt → ORCA 7 `NEB-TS` / `OptTS` + `Freq` + `IRC` → barrier summary & PES CSV.
- `doctor_workflows.py`: 7-tool scientific stack health check.
- Drop-in orchestrator Agent Skill (`skills/battery-ai4s-workflows/`).

### 中文
**`battery-ai4s-workflows v1.0.0` — 首个公开发布版本**
- 4 条固态锂电池与计算化学端到端流水线（`workflows/`）：WF1 配位精算与波谱全链路、WF2 固态电解质 MD 扩散与 3D Li⁺ 通道图、WF3 DFT 打标 → MACE 微调闭环、WF4 反应过渡态与势能面。
- `doctor_workflows.py`：7 套科研软件一键体检工具。
- 即插即用的全局总控 Agent Skill（`skills/battery-ai4s-workflows/`）。
