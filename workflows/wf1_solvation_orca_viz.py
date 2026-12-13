#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
WF1: Solvation / Coordination Refinement & Spectroscopy Pipeline
  AI4S-MLIP (GPU MACE/CHGNet) -> ORCA 7.0 (4-core 64-bit Opt+Freq / DLPNO / NMR)
  -> VESTA (.cube, .xyz) + Origin 2022 (IR .csv/.dat) + MATLAB/Python (.json) + Blender (.xyz) + REPORT.md

Example:
  python wf1_solvation_orca_viz.py --input li_h2o.xyz --name li_h2o --outdir ./wf1_demo \
      --charge 1 --mult 1 --method "r2SCAN-3c" --opt-freq --export-cubes --export-ir
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wf_common import (  # noqa: E402
    HARTREE_TO_EV,
    HARTREE_TO_KCAL,
    atoms_from_smiles,
    check_electron_parity,
    export_orca_cubes,
    export_orca_spectrum,
    init_project_dirs,
    launch_vesta,
    load_mlip_calculator,
    resolve_outdir,
    run_orca7,
    setup_ai4s_env,
    write_plain_xyz,
)

setup_ai4s_env()

import numpy as np  # noqa: E402
from ase.io import read, write  # noqa: E402
from ase.optimize import FIRE, LBFGS  # noqa: E402


def compute_li_coordination(atoms, cutoff_ang: float = 2.6) -> list[dict]:
    """Compute Li-X nearest neighbor distances for battery solvation reporting."""
    syms = atoms.get_chemical_symbols()
    pos = atoms.get_positions()
    rows = []
    for i, s in enumerate(syms):
        if s == "Li":
            for j, sj in enumerate(syms):
                if i == j or sj == "H":
                    continue
                d = float(np.linalg.norm(pos[i] - pos[j]))
                if d <= cutoff_ang:
                    rows.append({"li_idx": i, "neighbor_idx": j, "neighbor_elem": sj, "dist_ang": round(d, 4)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="WF1: AI4S-MLIP -> ORCA 7.0 -> VESTA/Origin/Blender")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--smiles", type=str, help="Input SMILES string")
    src.add_argument("--input", type=str, help="Input structure (.xyz/.mol/.cif/.pdb)")
    ap.add_argument("--name", type=str, default="solvation_job")
    ap.add_argument("--outdir", type=str, default="", help="Output directory (default: $AI4S_DELIVER_ROOT/<name> or ./projects/<name>)")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)

    # MLIP options
    ap.add_argument("--model", type=str, default="auto", help="auto | mace-off-medium | mace-mp-small | chgnet | .model")
    ap.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    ap.add_argument("--optimizer", type=str, default="LBFGS", choices=["LBFGS", "FIRE"])
    ap.add_argument("--fmax", type=float, default=0.02)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--skip-mlip", action="store_true")

    # ORCA 7.0 options
    ap.add_argument("--method", type=str, default="r2SCAN-3c", help="ORCA method/basis (e.g. 'r2SCAN-3c' or 'wB97X-D4 def2-TZVP RIJCOSX def2/J')")
    ap.add_argument("--solvent", type=str, default="", help="Optional CPCM solvent (e.g. Water, THF, Acetonitrile)")
    ap.add_argument("--opt-freq", action="store_true", help="Run Opt Freq (default if neither --sp-only nor --opt-freq)")
    ap.add_argument("--sp-only", action="store_true", help="Run EnGrad single-point only")
    ap.add_argument("--dlpno-sp", action="store_true", help="Follow Opt with DLPNO-CCSD(T) TightPNO/2026 single point")
    ap.add_argument("--nmr", action="store_true", help="Run follow-up TPSSh/def2-TZVP NMR shielding job")
    ap.add_argument("--nprocs", type=int, default=4)
    ap.add_argument("--maxcore", type=int, default=1500)
    ap.add_argument("--dry-run", action="store_true", help="Prepare inputs without running ORCA")

    # Post-processing hooks
    ap.add_argument("--export-cubes", action="store_true", help="Export density/HOMO/LUMO .cube for VESTA")
    ap.add_argument("--cube-grid", type=int, default=80)
    ap.add_argument("--export-ir", action="store_true", help="Export broadened IR .dat/.csv for Origin 2022")
    ap.add_argument("--export-json", action="store_true", help="Export orca_2json .json for MATLAB/Python")
    ap.add_argument("--export-molden", action="store_true", help="Export .molden.input for Multiwfn")
    ap.add_argument("--open-vesta", action="store_true", help="Launch VESTA on final structure after completion")
    args = ap.parse_args()

    dirs = init_project_dirs(resolve_outdir(args.outdir, args.name))
    atoms = atoms_from_smiles(args.smiles) if args.smiles else read(args.input)
    check_electron_parity(list(atoms.get_atomic_numbers()), args.charge, args.mult)

    # ------------------------------------------------------------------
    # Stage 1: GPU MLIP Pre-Optimization
    # ------------------------------------------------------------------
    mlip_info = {"skipped": args.skip_mlip}
    if not args.skip_mlip:
        calc, model_label, dev = load_mlip_calculator(
            args.model, device="auto", dtype=args.dtype, symbols=atoms.get_chemical_symbols()
        )
        atoms.calc = calc
        t0 = time.perf_counter()
        e0 = float(atoms.get_potential_energy())
        f0 = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
        opt_cls = LBFGS if args.optimizer == "LBFGS" else FIRE
        opt = opt_cls(atoms, logfile=str(dirs["mlip"] / f"{args.name}_mlip.log"))
        opt.run(fmax=args.fmax, steps=args.steps)
        dt = time.perf_counter() - t0
        e1 = float(atoms.get_potential_energy())
        f1 = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
        mlip_info = {
            "skipped": False,
            "model": model_label,
            "device": dev,
            "steps": int(opt.nsteps),
            "elapsed_s": round(dt, 3),
            "e_init_ev": round(e0, 6),
            "e_final_ev": round(e1, 6),
            "fmax_init_ev_a": round(f0, 6),
            "fmax_final_ev_a": round(f1, 6),
        }

    preopt_xyz = dirs["mlip"] / f"{args.name}_preopt.xyz"
    write_plain_xyz(preopt_xyz, atoms, comment=f"{args.name} MLIP pre-optimized")

    # Copy preopt xyz into 02_qc for clean relative * xyzfile reference
    qc_init_xyz = dirs["qc"] / f"{args.name}_init.xyz"
    shutil.copy2(preopt_xyz, qc_init_xyz)

    # ------------------------------------------------------------------
    # Stage 2: ORCA 7.0.0 Quantum Chemistry
    # ------------------------------------------------------------------
    task_kw = "EnGrad" if args.sp_only else "Opt Freq"
    solv_kw = f" CPCM({args.solvent})" if args.solvent else ""
    main_inp = dirs["qc"] / f"{args.name}_orca.inp"
    main_inp.write_text(
        f"! {args.method} {task_kw}{solv_kw}\n"
        f"%pal nprocs {args.nprocs} end\n"
        f"%maxcore {args.maxcore}\n"
        f"* xyzfile {args.charge} {args.mult} {qc_init_xyz.name}\n",
        encoding="utf-8",
    )

    qc_res = {"dry_run": args.dry_run, "inp": str(main_inp)}
    dlpno_res = None
    nmr_res = None
    cube_files: list[str] = []
    ir_csv: Path | None = None
    final_xyz = preopt_xyz

    if not args.dry_run:
        qc_res = run_orca7(
            main_inp,
            export_json=args.export_json,
            export_molden=args.export_molden,
        )
        orca_opt_xyz = main_inp.with_suffix(".xyz")
        if orca_opt_xyz.is_file():
            final_xyz = dirs["vesta"] / f"{args.name}_final.xyz"
            shutil.copy2(orca_opt_xyz, final_xyz)
            shutil.copy2(orca_opt_xyz, dirs["blender"] / f"{args.name}_final.xyz")
            atoms = read(str(final_xyz))
        else:
            final_xyz = dirs["vesta"] / f"{args.name}_final.xyz"
            shutil.copy2(preopt_xyz, final_xyz)
            shutil.copy2(preopt_xyz, dirs["blender"] / f"{args.name}_final.xyz")

        # Optional DLPNO-CCSD(T) TightPNO/2026 single point
        if args.dlpno_sp and qc_res.get("normal_termination"):
            dlpno_xyz = dirs["qc"] / f"{args.name}_for_dlpno.xyz"
            shutil.copy2(final_xyz, dlpno_xyz)
            dlpno_inp = dirs["qc"] / f"{args.name}_dlpno.inp"
            dlpno_inp.write_text(
                f"! DLPNO-CCSD(T) def2-TZVPP def2-TZVPP/C RIJK def2/JK TightPNO/2026{solv_kw}\n"
                f"%pal nprocs {args.nprocs} end\n"
                f"%maxcore {min(args.maxcore, 2000)}\n"
                f"* xyzfile {args.charge} {args.mult} {dlpno_xyz.name}\n",
                encoding="utf-8",
            )
            dlpno_res = run_orca7(dlpno_inp)

        # Optional NMR shielding
        if args.nmr and qc_res.get("normal_termination"):
            nmr_xyz = dirs["qc"] / f"{args.name}_for_nmr.xyz"
            shutil.copy2(final_xyz, nmr_xyz)
            nmr_inp = dirs["qc"] / f"{args.name}_nmr.inp"
            nmr_inp.write_text(
                f"! TPSSh def2-TZVP RIJCOSX def2/J NMR{solv_kw}\n"
                f"%pal nprocs {args.nprocs} end\n"
                f"%maxcore {args.maxcore}\n"
                "%eprnmr\n"
                "  Nuclei = all Li { shift }\n"
                "  Nuclei = all F  { shift }\n"
                "  Nuclei = all H  { shift }\n"
                "  Nuclei = all C  { shift }\n"
                "end\n"
                f"* xyzfile {args.charge} {args.mult} {nmr_xyz.name}\n",
                encoding="utf-8",
            )
            nmr_res = run_orca7(nmr_inp)

        # Stage 3: Post-processing (VESTA cubes, Origin IR spectrum)
        if args.export_cubes and qc_res.get("normal_termination"):
            cube_files = export_orca_cubes(
                main_inp.with_suffix(".gbw"),
                dirs["vesta"],
                homo_idx=qc_res.get("homo_idx"),
                lumo_idx=qc_res.get("lumo_idx"),
                grid=args.cube_grid,
            )

        if args.export_ir and qc_res.get("normal_termination") and not args.sp_only:
            ir_csv = export_orca_spectrum(main_inp.with_suffix(".out"), dirs["origin"], spec_type="IR")

        if args.open_vesta and final_xyz.is_file():
            launch_vesta(final_xyz)

    coord_rows = compute_li_coordination(atoms)

    # ------------------------------------------------------------------
    # Stage 4: Structured Summary & REPORT.md
    # ------------------------------------------------------------------
    summary = {
        "workflow": "WF1_Solvation_ORCA_Viz",
        "name": args.name,
        "formula": atoms.get_chemical_formula(),
        "natoms": len(atoms),
        "charge": args.charge,
        "mult": args.mult,
        "mlip": mlip_info,
        "orca_main": qc_res,
        "orca_dlpno": dlpno_res,
        "orca_nmr": nmr_res,
        "li_coordination": coord_rows,
        "vesta_cubes": cube_files,
        "origin_ir_csv": str(ir_csv) if ir_csv else None,
        "final_xyz": str(final_xyz),
    }
    (dirs["root"] / "wf1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        f"# WF1 Solvation & Spectroscopy Report: `{args.name}`",
        "",
        f"- **Formula / Atoms**: `{atoms.get_chemical_formula()}` ({len(atoms)} atoms), Charge `{args.charge}`, Multiplicity `{args.mult}`",
        f"- **MLIP Pre-Opt**: `{mlip_info.get('model', 'skipped')}` | steps={mlip_info.get('steps', 0)} | final `|F|max` = `{mlip_info.get('fmax_final_ev_a', 'n/a')}` eV/A",
        f"- **ORCA 7.0 Main Job**: `{args.method} {task_kw}{solv_kw}` ({args.nprocs} cores, `{args.maxcore}` MB/core)",
        f"  - Normal termination: `{qc_res.get('normal_termination')}` | Opt converged: `{qc_res.get('opt_converged')}` | Imag freqs: `{qc_res.get('imaginary_freq_count')}`",
        f"  - Final Energy: `{qc_res.get('final_energy_hartree')}` Ha (`{qc_res.get('final_energy_ev')}` eV)",
        f"  - HOMO / LUMO / Gap: `{qc_res.get('homo_ev')}` / `{qc_res.get('lumo_ev')}` / `{qc_res.get('homo_lumo_gap_ev')}` eV",
    ]
    thermo = qc_res.get("thermochemistry_hartree") or {}
    if thermo:
        md_lines.append(
            f"  - Thermochemistry (Ha): ZPE=`{thermo.get('zpe')}`, H=`{thermo.get('total_enthalpy')}`, G=`{thermo.get('final_gibbs_free_energy')}`"
        )
    if dlpno_res:
        md_lines.append(
            f"- **DLPNO-CCSD(T) TightPNO/2026**: Normal=`{dlpno_res.get('normal_termination')}`, E=`{dlpno_res.get('final_energy_hartree')}` Ha"
        )
    if coord_rows:
        md_lines += ["", "## Li+ Coordination Distances (<= 2.6 A)", "", "| Li idx | Neighbor | Distance (A) |", "|---|---|---|"]
        for r in coord_rows:
            md_lines.append(f"| {r['li_idx']} | {r['neighbor_elem']}{r['neighbor_idx']} | {r['dist_ang']} |")

    md_lines += [
        "",
        "## Deliverables & Next Visualization Commands",
        f"- **VESTA structure**: `VESTA \"{final_xyz}\"`",
        f"- **VESTA `.cube` files**: {len(cube_files)} exported in `03_viz_vesta/`",
        f"- **Origin 2022 IR spectrum**: `{ir_csv or 'not requested'}`",
        f"- **Blender 4K render input**: `{dirs['blender'] / (args.name + '_final.xyz')}`",
        f"- **MATLAB / Python JSON**: `{qc_res.get('json_path') or 'not requested'}`",
    ]
    (dirs["root"] / "REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if (args.dry_run or qc_res.get("normal_termination")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
