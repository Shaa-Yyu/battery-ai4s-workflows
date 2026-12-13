#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
WF2: Solid-State Electrolyte Supercell Relaxation, Multi-T Li+ Diffusion MD & 3D Channel Map
  .cif/POSCAR -> P1 Supercell -> GPU CHGNet/MACE-MP-0 Relax + Multi-T NVT MD
  -> Unwrapped Li+ MSD(t), D(T), Arrhenius Ea & sigma(300K) (.csv for Origin 2022)
  -> 3D Li+ Probability Density CHGCAR (li_prob_density.vasp for VESTA isosurfaces) + REPORT.md

Example:
  python wf2_electrolyte_md_diffusion.py --input LLZO.cif --name llzo --outdir ./wf2_llzo \
      --model chgnet --supercell 2 2 2 --temps 600 750 900 --steps 2000 --dt-fs 2.0
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wf_common import (  # noqa: E402
    E_CHARGE_C,
    KB_EV,
    KB_J,
    init_project_dirs,
    launch_vesta,
    load_mlip_calculator,
    resolve_outdir,
    setup_ai4s_env,
)

setup_ai4s_env()

import numpy as np  # noqa: E402
from ase import units  # noqa: E402
from ase.filters import FrechetCellFilter  # noqa: E402
from ase.io import read, write  # noqa: E402
from ase.io.trajectory import Trajectory  # noqa: E402
from ase.md.langevin import Langevin  # noqa: E402
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary  # noqa: E402
from ase.optimize import FIRE, LBFGS  # noqa: E402


def compute_unwrapped_msd(positions_list: list[np.ndarray], cell: np.ndarray, li_indices: np.ndarray) -> np.ndarray:
    """Compute exact unwrapped Li+ MSD(t) in Angstrom^2 using minimum-image step tracking."""
    inv_cell = np.linalg.inv(cell)
    n_frames = len(positions_list)
    unwrapped = np.zeros((n_frames, len(li_indices), 3), dtype=float)
    unwrapped[0] = positions_list[0][li_indices]
    for t in range(1, n_frames):
        dr = positions_list[t][li_indices] - positions_list[t - 1][li_indices]
        df = dr @ inv_cell
        df -= np.round(df)
        unwrapped[t] = unwrapped[t - 1] + (df @ cell)
    disp = unwrapped - unwrapped[0:1]
    msd = np.mean(np.sum(disp * disp, axis=2), axis=1)
    return msd


def write_vesta_prob_density_chgcar(
    base_atoms,
    positions_list: list[np.ndarray],
    li_indices: np.ndarray,
    out_path: Path,
    grid_spacing_ang: float = 0.25,
) -> tuple[int, int, int]:
    """Write a VASP5 CHGCAR-formatted 3D Li+ probability density grid directly readable by VESTA."""
    cell = base_atoms.cell.array
    lengths = np.linalg.norm(cell, axis=1)
    nx, ny, nz = [max(16, min(96, int(round(L / grid_spacing_ang)))) for L in lengths]
    inv_cell = np.linalg.inv(cell)

    grid = np.zeros((nx, ny, nz), dtype=float)
    for pos in positions_list:
        frac = (pos[li_indices] @ inv_cell) % 1.0
        ix = np.clip((frac[:, 0] * nx).astype(int), 0, nx - 1)
        iy = np.clip((frac[:, 1] * ny).astype(int), 0, ny - 1)
        iz = np.clip((frac[:, 2] * nz).astype(int), 0, nz - 1)
        np.add.at(grid, (ix, iy, iz), 1.0)

    # Normalize to probability density (counts per A^3) scaled by cell volume (VASP CHGCAR convention)
    n_samples = max(1, len(positions_list))
    vol = abs(float(np.linalg.det(cell)))
    voxel_vol = vol / (nx * ny * nz)
    prob_density = grid / (n_samples * voxel_vol)
    # VASP CHGCAR stores rho * V_cell
    chgcar_vals = prob_density * vol

    # Write POSCAR header via ASE, then append CHGCAR grid in Fortran (x fastest, then y, then z)
    tmp_poscar = out_path.with_suffix(".poscar_tmp")
    write(str(tmp_poscar), base_atoms, format="vasp", vasp5=True, direct=True)
    header = tmp_poscar.read_text(encoding="utf-8")
    tmp_poscar.unlink()

    flat = chgcar_vals.ravel(order="F")
    lines = [header.rstrip(), "", f"  {nx}  {ny}  {nz}"]
    for i in range(0, len(flat), 5):
        chunk = flat[i : i + 5]
        lines.append(" ".join(f"{v:17.10E}" for v in chunk))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return nx, ny, nz


def main() -> int:
    ap = argparse.ArgumentParser(description="WF2: Solid-State Electrolyte Relax + Multi-T MD + 3D Li+ Channel")
    ap.add_argument("--input", type=str, required=True, help="Input crystal (.cif / POSCAR / .vasp)")
    ap.add_argument("--name", type=str, default="electrolyte")
    ap.add_argument("--outdir", type=str, default="", help="Output directory (default: $AI4S_DELIVER_ROOT/<name> or ./projects/<name>)")
    ap.add_argument("--model", type=str, default="chgnet", help="chgnet | mace-mp-small | mace-mp-medium | path.model")
    ap.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    ap.add_argument("--supercell", nargs=3, type=int, default=[1, 1, 1], help="Supercell repeat nx ny nz")
    ap.add_argument("--relax-cell", action="store_true", help="Also relax lattice vectors via FrechetCellFilter")
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--relax-steps", type=int, default=120)
    ap.add_argument("--temps", nargs="+", type=float, default=[600.0, 750.0, 900.0], help="MD temperatures in K")
    ap.add_argument("--steps", type=int, default=1000, help="NVT MD steps per temperature")
    ap.add_argument("--dt-fs", type=float, default=2.0, help="MD timestep in fs")
    ap.add_argument("--sample-interval", type=int, default=5, help="Save trajectory every N steps")
    ap.add_argument("--friction", type=float, default=0.01, help="Langevin friction (1/fs)")
    ap.add_argument("--species", type=str, default="Li", help="Diffusing ion symbol (default Li)")
    ap.add_argument("--open-vesta", action="store_true")
    args = ap.parse_args()

    dirs = init_project_dirs(resolve_outdir(args.outdir, args.name))
    atoms = read(args.input)
    if any(x != 1 for x in args.supercell):
        atoms = atoms.repeat(tuple(args.supercell))
    atoms.pbc = True

    li_indices = np.array([i for i, s in enumerate(atoms.get_chemical_symbols()) if s == args.species], dtype=int)
    if len(li_indices) == 0:
        raise ValueError(f"No '{args.species}' atoms found in structure {args.input}.")

    calc, model_label, dev = load_mlip_calculator(
        args.model, device="auto", dtype=args.dtype, symbols=atoms.get_chemical_symbols()
    )
    atoms.calc = calc

    # ------------------------------------------------------------------
    # Stage 1: GPU Relaxation
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    e_init = float(atoms.get_potential_energy())
    target = FrechetCellFilter(atoms) if args.relax_cell else atoms
    opt = FIRE(target, logfile=str(dirs["mlip"] / f"{args.name}_relax.log"))
    opt.run(fmax=args.fmax, steps=args.relax_steps)
    e_relax = float(atoms.get_potential_energy())
    fmax_relax = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    relax_sec = time.perf_counter() - t0

    relaxed_cif = dirs["vesta"] / f"{args.name}_relaxed.cif"
    relaxed_poscar = dirs["vesta"] / f"{args.name}_relaxed.vasp"
    write(str(relaxed_cif), atoms)
    write(str(relaxed_poscar), atoms, format="vasp", vasp5=True, direct=True)
    shutil.copy2(relaxed_cif, dirs["blender"] / relaxed_cif.name)

    # ------------------------------------------------------------------
    # Stage 2: Multi-Temperature NVT MD & Diffusion Analysis
    # ------------------------------------------------------------------
    arrhenius_rows = []
    highest_T = max(args.temps)
    prob_density_path = dirs["vesta"] / f"{args.name}_{args.species.lower()}_prob_density.vasp"
    grid_shape = None
    vol_ang3 = abs(float(atoms.get_volume()))
    n_ion_cm3 = len(li_indices) / (vol_ang3 * 1e-24)

    for temp_k in sorted(args.temps):
        md_atoms = atoms.copy()
        md_atoms.calc = calc
        MaxwellBoltzmannDistribution(md_atoms, temperature_K=temp_k)
        Stationary(md_atoms)

        traj_path = dirs["mlip"] / f"{args.name}_md_{int(temp_k)}K.traj"
        traj = Trajectory(str(traj_path), "w", md_atoms)
        positions_rec = [md_atoms.get_positions().copy()]
        times_ps = [0.0]

        dyn = Langevin(md_atoms, args.dt_fs * units.fs, temperature_K=temp_k, friction=args.friction / units.fs)

        def _rec(a=md_atoms, step_holder=[0]):
            step_holder[0] += args.sample_interval
            positions_rec.append(a.get_positions().copy())
            times_ps.append(step_holder[0] * args.dt_fs / 1000.0)
            traj.write(a)

        dyn.attach(_rec, interval=args.sample_interval)
        t_md = time.perf_counter()
        dyn.run(args.steps)
        traj.close()
        md_elapsed = time.perf_counter() - t_md

        times_arr = np.array(times_ps, dtype=float)
        msd_arr = compute_unwrapped_msd(positions_rec, md_atoms.cell.array, li_indices)

        # Save MSD(t) CSV for Origin 2022
        msd_csv = dirs["origin"] / f"{args.name}_msd_{int(temp_k)}K.csv"
        with open(msd_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_ps", "msd_ang2"])
            for tt, mm in zip(times_arr, msd_arr):
                w.writerow([f"{tt:.6f}", f"{mm:.6f}"])

        # Linear fit on 20%..80% window -> D (cm^2/s) and Nernst-Einstein sigma (S/cm)
        i0 = max(1, int(0.2 * len(times_arr)))
        i1 = max(i0 + 2, int(0.8 * len(times_arr)))
        slope_a2_ps = float(np.polyfit(times_arr[i0:i1], msd_arr[i0:i1], 1)[0])
        D_cm2_s = max(0.0, slope_a2_ps / 6.0 * 1e-4)
        sigma_S_cm = (n_ion_cm3 * (E_CHARGE_C**2) * D_cm2_s) / (KB_J * temp_k)

        arrhenius_rows.append({
            "T_K": temp_k,
            "inv_T_1000_K": round(1000.0 / temp_k, 6),
            "D_cm2_s": D_cm2_s,
            "sigma_S_cm": sigma_S_cm,
            "log10_sigmaT": round(math.log10(sigma_S_cm * temp_k), 6) if sigma_S_cm > 0 else None,
            "final_msd_ang2": round(float(msd_arr[-1]), 4),
            "md_elapsed_s": round(md_elapsed, 2),
            "msd_csv": str(msd_csv),
        })

        # Export 3D Li+ probability density grid from the highest-T trajectory for VESTA
        if temp_k == highest_T:
            grid_shape = write_vesta_prob_density_chgcar(
                atoms, positions_rec[i0:], li_indices, prob_density_path
            )

    # Save Arrhenius CSV for Origin 2022
    arr_csv = dirs["origin"] / f"{args.name}_arrhenius.csv"
    with open(arr_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arrhenius_rows[0].keys()))
        w.writeheader()
        w.writerows(arrhenius_rows)

    # Arrhenius Ea fit if >= 2 positive D points
    pos_pts = [r for r in arrhenius_rows if r["D_cm2_s"] > 0]
    ea_ev = None
    sigma_300k_mS_cm = None
    if len(pos_pts) >= 2:
        x_invT = np.array([1.0 / r["T_K"] for r in pos_pts])
        y_lnD = np.array([math.log(r["D_cm2_s"]) for r in pos_pts])
        slope, intercept = np.polyfit(x_invT, y_lnD, 1)
        ea_ev = round(float(-slope * KB_EV), 4)
        D_300 = math.exp(intercept + slope / 300.0)
        sigma_300 = (n_ion_cm3 * (E_CHARGE_C**2) * D_300) / (KB_J * 300.0)
        sigma_300k_mS_cm = sigma_300 * 1e3

    if args.open_vesta and prob_density_path.is_file():
        launch_vesta(prob_density_path)

    summary = {
        "workflow": "WF2_Electrolyte_MD_Diffusion",
        "name": args.name,
        "formula": atoms.get_chemical_formula(),
        "natoms": len(atoms),
        "n_diffusing_ions": int(len(li_indices)),
        "species": args.species,
        "volume_ang3": round(vol_ang3, 3),
        "model": model_label,
        "device": dev,
        "relax": {
            "steps": int(opt.nsteps),
            "elapsed_s": round(relax_sec, 3),
            "e_init_ev": round(e_init, 6),
            "e_final_ev": round(e_relax, 6),
            "fmax_ev_a": round(fmax_relax, 6),
            "relaxed_cif": str(relaxed_cif),
        },
        "arrhenius_fit": {
            "Ea_ev": ea_ev,
            "extrapolated_sigma_300K_mS_cm": sigma_300k_mS_cm,
        },
        "md_temperatures": arrhenius_rows,
        "vesta_prob_density_chgcar": str(prob_density_path),
        "vesta_grid": grid_shape,
        "origin_arrhenius_csv": str(arr_csv),
    }
    (dirs["root"] / "wf2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        f"# WF2 Solid-State Electrolyte MD & Diffusion Report: `{args.name}`",
        "",
        f"- **Supercell Formula**: `{atoms.get_chemical_formula()}` ({len(atoms)} atoms, {len(li_indices)} `{args.species}` ions, V = `{vol_ang3:.2f}` A^3)",
        f"- **MLIP Engine**: `{model_label}` on `{dev}` (`{args.dtype}`)",
        f"- **Relaxation**: `{opt.nsteps}` steps (`{relax_sec:.2f}s`), E = `{e_relax:.4f}` eV, `|F|max` = `{fmax_relax:.4f}` eV/A",
        f"- **Arrhenius Fit**: `Ea` = `{ea_ev}` eV | Extrapolated `sigma(300K)` = `{sigma_300k_mS_cm:.4e}` mS/cm" if sigma_300k_mS_cm is not None else "- **Arrhenius Fit**: need >= 2 temperatures with positive diffusion",
        "",
        "## Temperature-Dependent Diffusion Summary",
        "",
        "| T (K) | 1000/T (K^-1) | D (cm^2/s) | sigma (S/cm) | Final MSD (A^2) |",
        "|---|---|---|---|---|",
    ]
    for r in arrhenius_rows:
        md_lines.append(
            f"| {r['T_K']:.0f} | {r['inv_T_1000_K']:.4f} | {r['D_cm2_s']:.3e} | {r['sigma_S_cm']:.3e} | {r['final_msd_ang2']:.3f} |"
        )
    md_lines += [
        "",
        "## Deliverables & Next Visualization Commands",
        f"- **VESTA 3D {args.species}+ Channel Map**: `VESTA \"{prob_density_path}\"` (grid `{grid_shape}` -> `Objects -> Properties -> Isosurfaces`)",
        f"- **VESTA Relaxed Crystal & Simulated XRD**: `VESTA \"{relaxed_cif}\"` (`Utilities -> Powder Diffraction Pattern`)",
        f"- **Origin 2022 Plots**: `{arr_csv}` + `04_plots_origin/{args.name}_msd_*K.csv`",
        f"- **Blender 4K Render Input**: `{dirs['blender'] / relaxed_cif.name}`",
    ]
    (dirs["root"] / "REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
