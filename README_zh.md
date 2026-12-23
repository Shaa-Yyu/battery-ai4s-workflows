<div align="center">

# 固态锂电池与 AI4S 全栈多软件工作流中心

**将 GPU 机器学习势（`MACE-OFF23` / `MACE-MP-0` / `CHGNet`）、`ORCA 7.0`、`Gaussian 09/16`、`VESTA`、`Origin`、`Blender` 与 `MATLAB` 串联为 4 条端到端一键流水线——附带 AI Agent 总控 Skill。**

[English](./README.md) | 简体中文

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![MLIP](https://img.shields.io/badge/MLIP-MACE%20%7C%20CHGNet-00A86B.svg)](https://github.com/ACEsuit/mace)
[![ORCA 7](https://img.shields.io/badge/QC-ORCA%207.0%20%7C%20Gaussian-1076B2.svg)](https://orcaforum.kofo.mpg.de)

</div>

---

> **分支说明**：
> - **`main`** *（当前分支）*：默认 Windows 原生及通用跨平台工作流主干。
> - **[`linux`](https://github.com/Shaa-Yyu/battery-ai4s-workflows/tree/linux)**：专为 **Windows 宿主机 + Linux 虚拟机 / WSL2 混合协作环境** 打造的分支——在 Linux 虚拟机/WSL2 内运行 GPU `AI4S-MLIP`（支持 `cuequivariance` 加速）与 Linux 版 `ORCA 7.0`（`OpenMPI 4.1.8`），通过共享盘将结果直接交给 Windows 宿主机上的 **VESTA / Origin / Blender** 可视化出图。内置 `.gitattributes` 换行保护、`LD_LIBRARY_PATH` 自动注入、`run_*_finetune.sh`、一键自检 `workflows/check_hybrid_env.sh` 与配置指南 `docs/WSL2_HYBRID_SETUP.md`*（暂不针对纯 Linux 服务器或超算 SLURM 集群）*。
>   ```bash
>   git clone -b linux https://github.com/Shaa-Yyu/battery-ai4s-workflows.git
>   ```

## 架构总览

固态锂电池研究同时跨越**分子尺度**（锂盐/聚合物配位、界面分解机理）与**周期性晶体尺度**（无机固态电解质超胞、Li⁺ 扩散通道、电导率与 XRD），常需在 7 套专业软件间反复倒腾格式。本仓库将整套流程固化为 **4 条可复现端到端流水线 + 7 软件体检脚本 + AI Agent 总控 Skill**。

```mermaid
flowchart LR
    U["自然语言 / CLI<br/>SMILES · .xyz · .cif · POSCAR"] --> WF1["WF1：配位精算与波谱<br/>MLIP -> ORCA 7 (r²SCAN-3c / DLPNO / NMR)"]
    U --> WF2["WF2：固态电解质 MD 扩散<br/>超胞弛豫 -> CHGNet/MACE 多温 NVT MD"]
    U --> WF3["WF3：主动学习微调 MACE<br/>MD 抽帧 -> ORCA EnGrad / G09 Force"]
    U --> WF4["WF4：分解反应过渡态与能垒<br/>MACE -> ORCA 7 NEB-TS / OptTS + IRC"]

    WF1 --> V["03_viz_vesta/<br/>.cube · .cif · .xyz · CHGCAR"]
    WF2 --> V
    WF4 --> V

    WF1 --> O["04_plots_origin/<br/>IR · MSD · Arrhenius · Parity · PES (.csv)"]
    WF2 --> O
    WF3 --> O
    WF4 --> O

    WF3 -->|"mace_run_train (8 GB 显存安全)"| FT["专属微调 .model"]
    FT -.-> WF1
    FT -.-> WF2

    V --> B["05_render_blender/ + REPORT.md<br/>论文插图套件与汇总报告"]
    O --> B
```

### AI4S 计算化学开源 Skill 系列（Shaa-Yyu）

| 仓库 | 定位 |
|---|---|
| **[battery-ai4s-workflows](https://github.com/Shaa-Yyu/battery-ai4s-workflows)** *(本仓库)* | 7 软件端到端工作流总控中心（`WF1–WF4` + 全栈体检 + 总控 Skill） |
| **[ai4s-mlip-g09-skill](https://github.com/Shaa-Yyu/ai4s-mlip-g09-skill)** | GPU 机器学习势 × Gaussian 09W/16 四模式深度联动（含 `External=MACE`、多构象筛、Force→extxyz） |
| **[orca-7-skill](https://github.com/Shaa-Yyu/orca-7-skill)** | 64 位 ORCA 7.0.0 专用 Skill（`SURFF`/`GOAT`/`SOLVATOR`、MS-MPI 预检运行器、日志解析、`.engrad`→`.extxyz`） |

---

## 4 条核心流水线

| 脚本 | 串联软件 | 自动交付物 |
|---|---|---|
| **`doctor_workflows.py`** | 全部 7 套软件 | 一键检测 Python MLIP（CUDA/MACE/CHGNet/ASE/pymatgen/RDKit）、ORCA 7 + MPI、Gaussian、VESTA、Origin、Blender、MATLAB 就绪状态 |
| **`wf1_solvation_orca_viz.py`** | MLIP → ORCA 7.0 → VESTA + Origin + Blender + MATLAB | GPU 预优化 → 4 核 `r²SCAN-3c Opt Freq`（可选 `CPCM`、`DLPNO-CCSD(T) TightPNO/2026`、`NMR`）→ 原生 `%plots` 导出 `density/homo/lumo.cube`、`orca_mapspc` 展宽 IR `.csv`/`.dat`、`orca_2json` `.json`、`orca_2mkl` `.molden.input`、`Li⁺` 配位键长表与 `REPORT.md` |
| **`wf2_electrolyte_md_diffusion.py`** | VESTA/pymatgen → CHGNet/MACE GPU → VESTA + Origin | P1 超胞弛豫 + 多温度 NVT MD → 精确去周期跳跃 `Li⁺` MSD(t)、扩散系数 $D(T)$、Arrhenius 活化能 $E_a$ 与外推室温电导率 $\sigma_{300\text{K}}$（`.csv` 给 Origin）+ **3D `Li⁺` 概率密度通道 CHGCAR**（`*_prob_density.vasp`，直接拖进 VESTA 画等值面） |
| **`wf3_active_learning_mace.py`** | MLIP → ORCA 7 `EnGrad` / G09 `Force` → `mace_run_train` → Origin | 轨迹抽帧 → 批量 DFT 能量/受力打标 → `REF_energy`/`REF_forces` `.extxyz`（含 train/valid 划分）→ 8 GB 显存安全微调脚本 + 验证集 `parity.csv` |
| **`wf4_reaction_ts_barrier.py`** | MLIP → ORCA 7 `NEB-TS`/`OptTS`+`Freq`+`IRC` → VESTA + Origin | GPU 端点预优化 → ORCA 7 `NEB-TS`/`OptTS` + 频率与可选 `IRC` → 自动计算活化能垒 $\Delta G^\ddagger$ 与反应自由能 $\Delta G_r$ + `pes_profile.csv` |

---

## 标准化单课题交付目录

每次运行自动创建（可通过 `--outdir` 或环境变量 `AI4S_DELIVER_ROOT` 指定，默认 `./projects/<课题名>/`）：

```text
<项目目录>/
├── REPORT.md             # 结构化汇总报告（能量/热力学/活化能/电导率 + 下一步画图命令）
├── wf*_summary.json      # 机器可读全量指标，方便批量整理论文表格
├── 01_mlip/              # GPU 弛豫结构、MD 轨迹 .traj、微调数据集 .extxyz 与训练脚本
├── 02_qc/                # ORCA 7 / Gaussian .inp/.gjf、.out/.log、.gbw、.engrad、.json、.molden.input
├── 03_viz_vesta/         # 给 VESTA 的 .cif、.xyz、density/HOMO/LUMO .cube、3D Li+ 通道 *_prob_density.vasp
├── 04_plots_origin/      # 给 Origin / Matplotlib 的 .csv 与 .dat（IR、MSD、Arrhenius、Parity、PES）
└── 05_render_blender/    # 给 Blender 4K Cycles 渲染的干净 .cif / .xyz
```

---

## 安装与快速上手

### 1. 配置环境变量
```powershell
# Windows PowerShell 示例（Linux/macOS 使用 export）
$env:AI4S_ROOT         = "你的\AI4S-MLIP\目录"        # 可选：用于缓存重定向
$env:ORCA_DIR          = "你的\ORCA\目录"             # orca.exe / orca 所在目录
$env:GAUSS_EXEDIR      = "你的\Gaussian\目录"         # 可选：Gaussian 09/16
$env:AI4S_DELIVER_ROOT = "你的\计算课题根目录"         # 可选：省略 --outdir 时的默认交付目录
```

### 2. 作为 AI Agent Skill 安装（可选）
将 `skills/battery-ai4s-workflows/` 复制到 `%USERPROFILE%\.gemini\config\skills\`（Windows）或 `~/.gemini/config/skills/`（Linux/macOS）即可全局生效。

### 3. 运行体检与 4 条流水线
```powershell
# 0) 全栈软件体检
python workflows/doctor_workflows.py

# 1) WF1：Li+ 溶剂化配位 Opt+Freq -> VESTA 轨道/密度 .cube + Origin 红外谱 + MATLAB JSON
python workflows/wf1_solvation_orca_viz.py `
  --input li_ec4.xyz --name li_ec4 --charge 1 --mult 1 `
  --method "r2SCAN-3c" --opt-freq --export-cubes --export-ir --export-json

# 2) WF2：无机固态电解质弛豫 + 多温 MD -> 3D Li+ 扩散通道 + Arrhenius CSV
python workflows/wf2_electrolyte_md_diffusion.py `
  --input LLZO.cif --name llzo --model chgnet --supercell 2 2 2 `
  --temps 600 750 900 --steps 2000

# 3) WF3：MD 抽帧 -> ORCA 7 EnGrad 打标 -> MACE 微调数据集 .extxyz
python workflows/wf3_active_learning_mace.py `
  --input md_900K.traj --name llzo_al --n-frames 30 --qc orca --method "r2SCAN-3c"

# 4) WF4：电解质分解反应过渡态与势能面
python workflows/wf4_reaction_ts_barrier.py `
  --reactant r.xyz --product p.xyz --name ec_decomp --method "r2SCAN-3c" --nimages 8
```

---

## 开源协议与第三方声明

- 本仓库脚本、模板与文档基于 **[MIT License](./LICENSE)** 开源。
- 所衔接的第三方专业软件（**ORCA 7.0**、**Gaussian**、**VESTA**、**Origin**、**Blender**、**MATLAB**）与预训练模型权重（**MACE-OFF23** ASL 学术许可、**MACE-MP-0** MIT、**CHGNet** BSD-3）不包含在本仓库内，请遵守各自官方许可与引用规范。
