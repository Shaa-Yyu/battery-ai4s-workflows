#!/usr/bin/env bash
set -euo pipefail

# One-command preflight for Windows Host + Linux VM / WSL2 Hybrid Environments
echo "======================================================================"
echo "  Battery AI4S Hybrid Environment Check (Windows Host + Linux VM/WSL2)"
echo "======================================================================"

ok=0
total=0

check() {
  local label="$1"
  local status="$2"
  local detail="$3"
  total=$((total + 1))
  if [[ "$status" == "PASS" ]]; then
    ok=$((ok + 1))
    printf "  [PASS] %-24s | %s\n" "$label" "$detail"
  else
    printf "  [MISS] %-24s | %s\n" "$label" "$detail"
  fi
}

# 1. Detect WSL2 / VM
if grep -qi microsoft /proc/version 2>/dev/null; then
  check "1. Linux Environment" "PASS" "WSL2 detected ($(uname -r))"
else
  check "1. Linux Environment" "PASS" "Linux VM detected ($(uname -r))"
fi

# 2. GPU passthrough (WSL2 uses Windows host NVIDIA driver — do NOT install Linux driver)
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)"
  check "2. NVIDIA GPU Passthrough" "PASS" "$gpu_name"
else
  check "2. NVIDIA GPU Passthrough" "MISS" "nvidia-smi unavailable (CPU mode or VM without GPU passthrough)"
fi

# 3. Python MLIP stack + optional cuequivariance
PY_BIN="${AI4S_PYTHON:-$(command -v python3 || command -v python || true)}"
if [[ -n "$PY_BIN" ]]; then
  py_info="$("$PY_BIN" -c "
import torch, ase, mace, chgnet
try:
    import cuequivariance
    cueq = 'cuequivariance=OK'
except Exception:
    cueq = 'cuequivariance=not-installed'
print(f'torch={torch.__version__} cuda={torch.cuda.is_available()} ase={ase.__version__} {cueq}')
" 2>/dev/null || true)"
  if [[ -n "$py_info" ]]; then
    check "3. AI4S-MLIP Python" "PASS" "$py_info"
  else
    check "3. AI4S-MLIP Python" "MISS" "Activate your MLIP venv or set AI4S_PYTHON"
  fi
else
  check "3. AI4S-MLIP Python" "MISS" "python3 not found"
fi

# 4. OpenMPI 4.1.x + Linux ORCA 7
orca_bin="${ORCA_DIR:+${ORCA_DIR}/orca}"
[[ -z "$orca_bin" ]] && orca_bin="$(command -v orca || true)"
mpi_ver="$(mpirun --version 2>/dev/null | head -n1 || echo 'not found')"
if [[ -n "$orca_bin" && -x "$orca_bin" ]]; then
  check "4. Linux ORCA 7 + MPI" "PASS" "orca=$orca_bin | $mpi_ver"
else
  check "4. Linux ORCA 7 + MPI" "MISS" "Set ORCA_DIR (expected OpenMPI 4.1.8; found: $mpi_ver)"
fi

# 5. Windows Host Shared Deliverable Mount (WSL2 /mnt/* or VMware /mnt/hgfs/*)
share_dir="${AI4S_HOST_SHARE:-${AI4S_DELIVER_ROOT:-}}"
if [[ -n "$share_dir" && -d "$share_dir" && -w "$share_dir" ]]; then
  check "5. Host Shared Mount" "PASS" "Writable: $share_dir"
elif [[ -n "$share_dir" ]]; then
  check "5. Host Shared Mount" "MISS" "Not writable or missing: $share_dir"
else
  check "5. Host Shared Mount" "MISS" "Set AI4S_HOST_SHARE (e.g. /mnt/h/ComputationalChemistry or /mnt/hgfs/Share)"
fi

echo "======================================================================"
echo "  SUMMARY: ${ok}/${total} checks passed"
echo "======================================================================"
