#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
7-Tool Local Scientific Stack Health Check (portable via env vars & PATH).

Usage:
  python workflows/doctor_workflows.py [--json]
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wf_common import get_tools, setup_ai4s_env  # noqa: E402

setup_ai4s_env()


def check_tool(name: str, ok: bool, detail: str) -> dict:
    tag = "PASS" if ok else "MISS"
    print(f"  [{tag}] {name:<22s} | {detail}")
    return {"tool": name, "ok": ok, "detail": detail}


def main() -> int:
    tools = get_tools()
    is_win = sys.platform == "win32"
    exe_ext = ".exe" if is_win else ""

    print("=" * 78)
    print("  AI4S Solid-State Battery Scientific Stack Doctor")
    print("=" * 78)
    results = []

    # 1. MLIP Python stack
    try:
        import ase
        import chgnet  # noqa: F401
        import mace  # noqa: F401
        import pymatgen  # noqa: F401
        import rdkit  # noqa: F401
        import torch

        cuda = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda else "CPU only"
        detail = f"torch {torch.__version__} ({gpu_name}), ASE {ase.__version__}, MACE/CHGNet/RDKit/pymatgen OK"
        results.append(check_tool("1. MLIP Stack (Python)", True, detail))
    except Exception as exc:
        results.append(check_tool("1. MLIP Stack (Python)", False, repr(exc)))

    # 2. ORCA 7.0 + MPI
    orca_dir = Path(tools["orca_dir"]) if tools["orca_dir"] else None
    orca_exe = (orca_dir / f"orca{exe_ext}") if orca_dir else None
    mpi_ok = bool(shutil.which("mpiexec") or (tools["msmpi_bin"] and (Path(tools["msmpi_bin"]) / "mpiexec.exe").is_file()))
    results.append(
        check_tool(
            "2. ORCA 7 + MPI",
            bool(orca_exe and orca_exe.is_file()),
            f"orca={orca_exe if (orca_exe and orca_exe.is_file()) else 'not found'}, mpi={mpi_ok}",
        )
    )

    # 3. Gaussian 09 / 16
    g_dir = Path(tools["g09_dir"]) if tools["g09_dir"] else None
    g_exe = next(
        (g_dir / n for n in ([f"g16{exe_ext}", f"g09{exe_ext}"]) if g_dir and (g_dir / n).is_file()),
        None,
    )
    results.append(
        check_tool(
            "3. Gaussian (opt)",
            g_exe is not None,
            str(g_exe) if g_exe else "not found (set GAUSS_EXEDIR or add to PATH)",
        )
    )

    # 4. VESTA
    v = tools["vesta_exe"]
    results.append(check_tool("4. VESTA (opt)", bool(v and Path(v).is_file()), v or "not found (set VESTA_EXE or PATH)"))

    # 5. Origin
    o = tools["origin_exe"]
    results.append(check_tool("5. Origin (opt)", bool(o and Path(o).is_file()), o or "not found (set ORIGIN_EXE)"))

    # 6. Blender
    b = tools["blender_exe"]
    results.append(check_tool("6. Blender (opt)", bool(b and Path(b).is_file()), b or "not found (set BLENDER_EXE or PATH)"))

    # 7. MATLAB
    m = tools["matlab_exe"]
    results.append(check_tool("7. MATLAB (opt)", bool(m and Path(m).is_file()), m or "not found (set MATLAB_EXE or PATH)"))

    n_ok = sum(1 for r in results if r["ok"])
    print("=" * 78)
    print(f"  SUMMARY: {n_ok}/{len(results)} tools detected")
    print("=" * 78)
    if "--json" in sys.argv:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if results[0]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
