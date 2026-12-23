#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
WF3: Active-Learning DFT Labeling -> MACE Fine-Tuning Pipeline
  Trajectory (.traj/.extxyz/.xyz) -> Frame Subsampling -> Batch ORCA 7 EnGrad (or Gaussian Force)
  -> .extxyz (REF_energy / REF_forces, eV & eV/A) -> 8 GB VRAM Safe mace_run_train Script
  -> Optional Live Training + Validation Parity CSV (for Origin / Matplotlib) + REPORT.md

Example:
  python wf3_active_learning_mace.py --input md.traj --name li_electrolyte_al \
      --n-frames 20 --qc orca --method "r2SCAN-3c" --charge 0 --mult 1 --foundation small
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wf_common import (  # noqa: E402
    BOHR_TO_ANG,
    HARTREE_PER_BOHR_TO_EV_PER_ANG,
    HARTREE_TO_EV,
    check_electron_parity,
    get_tools,
    init_project_dirs,
    resolve_outdir,
    run_orca7,
    setup_ai4s_env,
    write_plain_xyz,
)

setup_ai4s_env()

import numpy as np  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.io import read, write  # noqa: E402

GEOM_PAT = re.compile(
    r"(?:Standard|Input) orientation:\s*\n\s*-+\s*\n.*?\n.*?\n\s*-+\s*\n(.*?)\n\s*-+",
    re.S,
)
SCF_PAT = re.compile(r"SCF Done:\s+E\(([^)]+)\)\s*=\s*([-+]?\d+\.\d+(?:[Ee][+-]?\d+)?)")
FORCE_PAT = re.compile(r"Forces \(Hartrees/Bohr\)\s*\n[^\n]*\n\s*-+\s*\n(.*?)\n\s*-+", re.S)


def parse_orca_engrad(engrad_path: Path) -> Atoms | None:
    lines = [
        ln.strip()
        for ln in engrad_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if len(lines) < 5:
        return None
    natoms = int(lines[0])
    e_ha = float(lines[1])
    grads = np.array([float(lines[2 + i]) for i in range(3 * natoms)], dtype=float).reshape((natoms, 3))
    c_start = 2 + 3 * natoms
    toks, coords_bohr = [], []
    for a in range(natoms):
        parts = lines[c_start + a].split()
        toks.append(parts[0])
        coords_bohr.append([float(parts[1]), float(parts[2]), float(parts[3])])
    coords_ang = np.array(coords_bohr, dtype=float) * BOHR_TO_ANG
    forces = -grads * HARTREE_PER_BOHR_TO_EV_PER_ANG
    if all(t.isdigit() for t in toks):
        atoms = Atoms(numbers=[int(t) for t in toks], positions=coords_ang)
    else:
        atoms = Atoms(symbols=toks, positions=coords_ang)
    atoms.info["REF_energy"] = e_ha * HARTREE_TO_EV
    atoms.arrays["REF_forces"] = forces
    atoms.info["source_file"] = engrad_path.name
    return atoms


def parse_gaussian_force_log(log_path: Path) -> Atoms | None:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if "Normal termination of Gaussian" not in text or "Error termination" in text:
        return None
    geoms = GEOM_PAT.findall(text)
    scfs = SCF_PAT.findall(text)
    fblocks = FORCE_PAT.findall(text)
    if not geoms or not scfs or not fblocks:
        return None
    nums, pos = [], []
    for ln in geoms[-1].strip().splitlines():
        p = ln.split()
        if len(p) >= 6:
            nums.append(int(p[1]))
            pos.append([float(p[3]), float(p[4]), float(p[5])])
    forces = []
    for ln in fblocks[-1].strip().splitlines():
        p = ln.split()
        if len(p) >= 5:
            forces.append([float(p[2]), float(p[3]), float(p[4])])
    if len(nums) != len(forces) or not nums:
        return None
    atoms = Atoms(numbers=nums, positions=np.array(pos, dtype=float))
    atoms.info["REF_energy"] = float(scfs[-1][1]) * HARTREE_TO_EV
    atoms.arrays["REF_forces"] = np.array(forces, dtype=float) * HARTREE_PER_BOHR_TO_EV_PER_ANG
    atoms.info["source_file"] = log_path.name
    return atoms


def sample_frames(frames: list[Atoms], n_frames: int) -> list[Atoms]:
    if len(frames) <= n_frames:
        return [f.copy() for f in frames]
    idxs = np.linspace(0, len(frames) - 1, n_frames, dtype=int)
    return [frames[int(i)].copy() for i in idxs]


def main() -> int:
    ap = argparse.ArgumentParser(description="WF3: Active Learning DFT Labeling -> MACE Fine-Tuning")
    ap.add_argument("--input", type=str, required=True, help="Input trajectory (.traj/.extxyz/.xyz) or folder of .xyz")
    ap.add_argument("--name", type=str, default="mace_al")
    ap.add_argument("--outdir", type=str, default="", help="Output directory (default: $AI4S_DELIVER_ROOT/<name> or ./projects/<name>)")
    ap.add_argument("--n-frames", type=int, default=20, help="Max frames to sample and label")
    ap.add_argument("--qc", type=str, default="orca", choices=["orca", "g09"], help="DFT labeling backend")
    ap.add_argument("--method", type=str, default="r2SCAN-3c", help="ORCA method (e.g. r2SCAN-3c) or Gaussian route")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--nprocs", type=int, default=4)
    ap.add_argument("--maxcore", type=int, default=1500, help="ORCA MB/core")
    ap.add_argument("--max-force", type=float, default=20.0, help="Drop frames with |F|max > threshold (eV/A)")
    ap.add_argument("--split-valid", type=float, default=0.15)
    ap.add_argument("--foundation", type=str, default="medium", help="MACE foundation: small | medium | large | path/to/model")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--run-train", action="store_true", help="Execute mace_run_train after labeling")
    ap.add_argument("--dry-run", action="store_true", help="Sample frames and prepare inputs without running DFT")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tools = get_tools()
    dirs = init_project_dirs(resolve_outdir(args.outdir, args.name))
    in_path = Path(args.input)
    if in_path.is_dir():
        raw_frames = [read(str(p)) for p in sorted(in_path.glob("*.xyz"))]
    else:
        loaded = read(str(in_path), index=":")
        raw_frames = loaded if isinstance(loaded, list) else [loaded]

    if not raw_frames:
        raise ValueError(f"No frames found in {args.input}")

    sampled = sample_frames(raw_frames, args.n_frames)
    check_electron_parity(list(sampled[0].get_atomic_numbers()), args.charge, args.mult)
    write(str(dirs["mlip"] / f"{args.name}_sampled.extxyz"), sampled, format="extxyz")

    labeled: list[Atoms] = []
    skipped: list[dict] = []

    for idx, fr in enumerate(sampled, start=1):
        tag = f"frame_{idx:04d}"
        fr_xyz = dirs["qc"] / f"{tag}.xyz"
        write_plain_xyz(fr_xyz, fr, comment=f"WF3 sampled {tag}")

        if args.qc == "orca":
            inp = dirs["qc"] / f"{tag}.inp"
            inp.write_text(
                f"! {args.method} EnGrad\n"
                f"%pal nprocs {args.nprocs} end\n"
                f"%maxcore {args.maxcore}\n"
                f"* xyzfile {args.charge} {args.mult} {fr_xyz.name}\n",
                encoding="utf-8",
            )
            if args.dry_run:
                continue
            res = run_orca7(inp)
            if not res.get("normal_termination"):
                skipped.append({"frame": tag, "reason": "ORCA did not terminate normally"})
                continue
            eg = inp.with_suffix(".engrad")
            if not eg.is_file():
                skipped.append({"frame": tag, "reason": "missing .engrad"})
                continue
            at = parse_orca_engrad(eg)
            if at is None:
                skipped.append({"frame": tag, "reason": "failed parsing .engrad"})
                continue
        else:
            g09_route = args.method if "force" in args.method.lower() else f"#p {args.method} Int=UltraFine Force"
            gjf = dirs["qc"] / f"{tag}.gjf"
            lines = [
                f"%chk={tag}.chk",
                f"%nprocshared={args.nprocs}",
                "%mem=1GB",
                g09_route if g09_route.startswith("#") else f"#p {g09_route}",
                "",
                f"WF3 Force label {tag}",
                "",
                f"{args.charge} {args.mult}",
            ]
            for s, p in zip(fr.get_chemical_symbols(), fr.get_positions()):
                lines.append(f"{s:<2s} {p[0]:14.8f} {p[1]:14.8f} {p[2]:14.8f}")
            gjf.write_text("\n".join(lines) + "\n\n\n", encoding="utf-8")
            if args.dry_run:
                continue
            if not tools["g09_dir"]:
                raise FileNotFoundError("GAUSS_EXEDIR not set and Gaussian not on PATH.")
            exe_ext = ".exe" if sys.platform == "win32" else ""
            g_exe = next(
                (Path(tools["g09_dir"]) / f"{n}{exe_ext}" for n in ("g16", "g09") if (Path(tools["g09_dir"]) / f"{n}{exe_ext}").is_file()),
                None,
            )
            if g_exe is None:
                raise FileNotFoundError(f"g09/g16 executable not found in {tools['g09_dir']}")
            env = os.environ.copy()
            env["GAUSS_EXEDIR"] = tools["g09_dir"]
            scr = tools["g09_scrdir"] or str(dirs["qc"] / "_gscr")
            os.makedirs(scr, exist_ok=True)
            env["GAUSS_SCRDIR"] = scr
            log = gjf.with_suffix(".log")
            subprocess.run([str(g_exe), str(gjf), str(log)], cwd=str(dirs["qc"]), env=env)
            at = parse_gaussian_force_log(log)
            if at is None:
                skipped.append({"frame": tag, "reason": "Gaussian Force parse failed or abnormal termination"})
                continue

        fmax = float(np.linalg.norm(at.arrays["REF_forces"], axis=1).max())
        if fmax > args.max_force:
            skipped.append({"frame": tag, "reason": f"|F|max={fmax:.2f} > {args.max_force}"})
            continue
        labeled.append(at)

    all_extxyz = dirs["mlip"] / f"{args.name}_dataset.extxyz"
    train_extxyz = dirs["mlip"] / f"{args.name}_train.extxyz"
    valid_extxyz = dirs["mlip"] / f"{args.name}_valid.extxyz"

    if labeled:
        write(str(all_extxyz), labeled, format="extxyz")
        rng = random.Random(args.seed)
        shuf = list(labeled)
        rng.shuffle(shuf)
        if len(shuf) >= 2:
            n_val = max(1, int(round(len(shuf) * args.split_valid)))
            write(str(train_extxyz), shuf[n_val:], format="extxyz")
            write(str(valid_extxyz), shuf[:n_val], format="extxyz")
        else:
            write(str(train_extxyz), shuf, format="extxyz")
            write(str(valid_extxyz), shuf, format="extxyz")

    mace_train_bin = shutil.which("mace_run_train") or str(Path(sys.executable).parent / ("mace_run_train.exe" if sys.platform == "win32" else "mace_run_train"))
    train_cmd = [
        mace_train_bin,
        f"--name={args.name}_ft",
        f"--foundation_model={args.foundation}",
        f"--train_file={train_extxyz.name}",
        f"--valid_file={valid_extxyz.name}",
        "--energy_key=REF_energy",
        "--forces_key=REF_forces",
        "--E0s=average",
        "--multiheads_finetuning=False",
        f"--batch_size={args.batch_size}",
        f"--valid_batch_size={args.batch_size}",
        f"--max_num_epochs={args.epochs}",
        "--lr=0.001",
        "--forces_weight=100.0",
        "--energy_weight=1.0",
        "--ema",
        "--ema_decay=0.99",
        "--swa",
        "--device=cuda",
        "--default_dtype=float32",
        f"--seed={args.seed}",
    ]

    train_script = dirs["mlip"] / f"run_{args.name}_finetune.ps1"
    train_script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f"Push-Location '{dirs['mlip']}'\n"
        + f"& '{train_cmd[0]}' " + " `\n  ".join(f"'{a}'" for a in train_cmd[1:]) + "\n"
        "Pop-Location\n",
        encoding="utf-8-sig",
    )

    train_sh = dirs["mlip"] / f"run_{args.name}_finetune.sh"
    sh_body = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'cd "{dirs["mlip"]}"\n'
        + f'"{train_cmd[0]}" \\\n  '
        + " \\\n  ".join(f'"{a}"' for a in train_cmd[1:])
        + "\n"
    )
    train_sh.write_bytes(sh_body.encode("utf-8"))
    if sys.platform != "win32":
        train_sh.chmod(0o755)

    train_ran = False
    parity_csv = None
    if args.run_train and labeled:
        proc = subprocess.run(train_cmd, cwd=str(dirs["mlip"]))
        train_ran = proc.returncode == 0
        model_cands = sorted(dirs["mlip"].glob(f"{args.name}_ft*.model"))
        if train_ran and model_cands:
            from mace.calculators import MACECalculator
            calc = MACECalculator(model_paths=str(model_cands[-1]), device="cuda", default_dtype="float32")
            val_frs = read(str(valid_extxyz), index=":")
            if not isinstance(val_frs, list):
                val_frs = [val_frs]
            parity_csv = dirs["origin"] / f"{args.name}_energy_parity.csv"
            with open(parity_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame_idx", "natoms", "dft_energy_ev", "mlip_energy_ev", "abs_err_mev_per_atom"])
                for i, vf in enumerate(val_frs):
                    vf.calc = calc
                    e_pred = float(vf.get_potential_energy())
                    e_dft = float(vf.info["REF_energy"])
                    err_mev = abs(e_pred - e_dft) / len(vf) * 1000.0
                    w.writerow([i, len(vf), f"{e_dft:.6f}", f"{e_pred:.6f}", f"{err_mev:.4f}"])

    summary = {
        "workflow": "WF3_Active_Learning_MACE",
        "name": args.name,
        "qc_backend": args.qc,
        "sampled_frames": len(sampled),
        "labeled_frames": len(labeled),
        "skipped_count": len(skipped),
        "skipped": skipped,
        "dataset_extxyz": str(all_extxyz) if labeled else None,
        "train_extxyz": str(train_extxyz) if labeled else None,
        "valid_extxyz": str(valid_extxyz) if labeled else None,
        "finetune_script": str(train_script),
        "train_executed": train_ran,
        "parity_csv": str(parity_csv) if parity_csv else None,
    }
    (dirs["root"] / "wf3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        f"# WF3 Active-Learning MACE Fine-Tuning Report: `{args.name}`",
        "",
        f"- **QC Backend**: `{args.qc}` (`{args.method}`)",
        f"- **Frames**: sampled `{len(sampled)}`, labeled `{len(labeled)}`, skipped `{len(skipped)}`",
        f"- **Foundation Model**: `{args.foundation}`",
        f"- **Dataset**: `{all_extxyz}` (`train`/`valid` split `{1 - args.split_valid:.0%}` / `{args.split_valid:.0%}`)",
        f"- **Fine-Tuning Script (8 GB VRAM Safe)**: `{train_script}`",
        f"- **Origin Parity CSV**: `{parity_csv or 'run with --run-train to generate'}`",
    ]
    (dirs["root"] / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if (args.dry_run or len(labeled) > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
