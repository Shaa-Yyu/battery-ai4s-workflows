# Windows Host + Linux VM / WSL2 Hybrid Setup Guide

> **Branch Scope (`linux` branch)**: This branch is specifically designed for **Windows Host + Linux VM / WSL2** hybrid workstations — running fast Linux compute (**AI4S-MLIP + `cuequivariance` + Linux ORCA 7.0**) inside Linux while keeping GUI visualization & publication plotting (**VESTA, Origin, Blender, MATLAB**) on the Windows host. *(Standalone Linux HPC / SLURM clusters are intentionally out of scope for this branch.)*

---

## Architecture: Compute in Linux, Visualize on Windows

```text
Linux VM / WSL2 (Fast Native ext4 Scratch: ~/ai4s_scratch)
  ├── AI4S-MLIP (CUDA PyTorch + MACE + cuequivariance + CHGNet + ASE + RDKit)
  └── Linux ORCA 7.0.0 (OpenMPI 4.1.8, optional NVIDIA GPU build)
           │
           │  Auto-deliver final outputs (03_viz_vesta/, 04_plots_origin/, REPORT.md)
           ▼
Windows Host Shared Mount (WSL2: /mnt/h/ComputationalChemistry  |  VMware: /mnt/hgfs/Share)
  ├── VESTA 3.90+   -> Open .cif, .cube, *_prob_density.vasp
  ├── Origin 2022   -> Plot IR / MSD / Arrhenius / Parity / PES .csv
  └── Blender / MATLAB -> 4K Cycles render & orca_2json analysis
```

> **Performance Tip**: Always keep active scratch / calculation working directories on Linux's native `ext4` filesystem (e.g. `~/ai4s_scratch`), which is 3–5× faster than running heavy I/O directly on `/mnt/*` shared mounts. Copy or set `--outdir` / `AI4S_HOST_SHARE` for final deliverables.

---

## Quick Setup (WSL2 Ubuntu 24.04 LTS Example)

### 1. Enable WSL2 (on Windows PowerShell)
```powershell
wsl --install -d Ubuntu-24.04
```
> **Important for GPU passthrough**: On WSL2, your Windows NVIDIA driver is automatically exposed to Linux (`nvidia-smi` works out of the box). **Do NOT install a Linux NVIDIA display driver inside WSL2.**

### 2. Install Linux AI4S-MLIP with `uv` + `cuequivariance`
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p ~/ai4s-mlip && cd ~/ai4s-mlip
uv venv .venv --python 3.11
source .venv/bin/activate

# PyTorch CUDA + MLIP stack
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install ase pymatgen rdkit mace-torch chgnet

# Optional Linux speedup for MACE (2–4x faster GPU inference & fine-tuning)
uv pip install cuequivariance cuequivariance-torch cuequivariance-ops-torch-cu12
```
*Reuse existing Windows MACE weights without re-downloading:*
```bash
export XDG_CACHE_HOME="/mnt/d/Professional/AI4S-MLIP/cache/xdg"   # adjust drive/path
```

### 3. Install OpenMPI 4.1.8 + Linux ORCA 7.0.0
1. Download **ORCA 7.0.0 Linux x86-64 (AVX2)** (or **Linux NVIDIA GPU version**) from the official [ORCA Forum](https://orcaforum.kofo.mpg.de) and unpack to `~/opt/orca_7_0_0`.
2. Install **OpenMPI 4.1.8** (matched to ORCA 7.0 Linux binaries) and add to `~/.bashrc`:
```bash
export AI4S_ROOT="$HOME/ai4s-mlip"
export ORCA_DIR="$HOME/opt/orca_7_0_0"
export OPENMPI_DIR="$HOME/opt/openmpi-4.1.8"
export PATH="$ORCA_DIR:$OPENMPI_DIR/bin:$PATH"
export LD_LIBRARY_PATH="$ORCA_DIR:$OPENMPI_DIR/lib:${LD_LIBRARY_PATH:-}"

# Point to your Windows host shared folder (WSL2 /mnt/... or VMware /mnt/hgfs/...)
export AI4S_DELIVER_ROOT="/mnt/h/ComputationalChemistry"
export AI4S_HOST_SHARE="$AI4S_DELIVER_ROOT"
```

### 4. Verify Hybrid Readiness
```bash
chmod +x workflows/check_hybrid_env.sh
./workflows/check_hybrid_env.sh
```
