#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
WF4: Reaction Mechanism, Transition State (NEB-TS / OptTS) & Energy Barrier Pipeline
  Reactant + Product (.xyz) -> GPU MACE Endpoint Pre-Opt -> ORCA 7.0 Endpoint Opt+Freq
  + NEB-TS (or OptTS from TS guess) + Freq (+ optional IRC) -> PES Profile CSV (Origin 2022)
  + Structures (VESTA / Blender) + REPORT.md

Example:
  python wf4_reaction_ts_barrier.py --reactant r.xyz --product p.xyz --name ec_ring_open \
      --outdir ./wf4_ts --charge 0 --mult 1 --method "r2SCAN-3c" --nimages 8
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wf_common import (  # noqa: E402
    HARTREE_TO_EV,
    HARTREE_TO_KCAL,
    check_electron_parity,
    init_project_dirs,
    load_mlip_calculator,
    resolve_outdir,
    run_orca7,
    setup_ai4s_env,
    write_plain_xyz,
)

setup_ai4s_env()

from ase.io import read, write  # noqa: E402
from ase.optimize import LBFGS  # noqa: E402


def preopt_endpoint(atoms, calc, fmax: float, steps: int, log_path: Path):
    work = atoms.copy()
    work.calc = calc
    LBFGS(work, logfile=str(log_path)).run(fmax=fmax, steps=steps)
    return work


def main() -> int:
    ap = argparse.ArgumentParser(description="WF4: Reaction TS & Barrier Pipeline (MLIP -> ORCA 7 NEB-TS/OptTS)")
    ap.add_argument("--reactant", type=str, required=True, help="Reactant structure (.xyz/.mol)")
    ap.add_argument("--product", type=str, required=True, help="Product structure (.xyz/.mol)")
    ap.add_argument("--ts-guess", type=str, default="", help="Optional TS guess .xyz (uses OptTS instead of NEB-TS)")
    ap.add_argument("--name", type=str, default="reaction_ts")
    ap.add_argument("--outdir", type=str, default="", help="Output directory (default: $AI4S_DELIVER_ROOT/<name> or ./projects/<name>)")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--model", type=str, default="auto")
    ap.add_argument("--method", type=str, default="r2SCAN-3c")
    ap.add_argument("--solvent", type=str, default="")
    ap.add_argument("--nimages", type=int, default=8, help="NEB intermediate images")
    ap.add_argument("--irc", action="store_true", help="Follow converged TS with ORCA 7 IRC")
    ap.add_argument("--nprocs", type=int, default=4)
    ap.add_argument("--maxcore", type=int, default=1500)
    ap.add_argument("--skip-mlip", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Prepare pre-optimized endpoints and ORCA .inp without running ORCA")
    args = ap.parse_args()

    dirs = init_project_dirs(resolve_outdir(args.outdir, args.name))
    r_atoms = read(args.reactant)
    p_atoms = read(args.product)
    if len(r_atoms) != len(p_atoms):
        raise ValueError(f"Atom count mismatch: reactant={len(r_atoms)}, product={len(p_atoms)}")
    check_electron_parity(list(r_atoms.get_atomic_numbers()), args.charge, args.mult)

    # ------------------------------------------------------------------
    # Stage 1: GPU MLIP Endpoint Pre-Optimization
    # ------------------------------------------------------------------
    if not args.skip_mlip:
        calc, model_label, _ = load_mlip_calculator(
            args.model, device="auto", dtype="float64", symbols=r_atoms.get_chemical_symbols()
        )
        r_atoms = preopt_endpoint(r_atoms, calc, 0.02, 400, dirs["mlip"] / "reactant_mlip.log")
        p_atoms = preopt_endpoint(p_atoms, calc, 0.02, 400, dirs["mlip"] / "product_mlip.log")
    else:
        model_label = "skipped"

    r_pre = dirs["qc"] / "reactant_init.xyz"
    p_pre = dirs["qc"] / "product_init.xyz"
    write_plain_xyz(r_pre, r_atoms, comment="WF4 reactant pre-optimized")
    write_plain_xyz(p_pre, p_atoms, comment="WF4 product pre-optimized")
    shutil.copy2(r_pre, dirs["mlip"] / "reactant_preopt.xyz")
    shutil.copy2(p_pre, dirs["mlip"] / "product_preopt.xyz")

    solv_kw = f" CPCM({args.solvent})" if args.solvent else ""

    # Prepare Reactant, Product, and TS ORCA inputs
    r_inp = dirs["qc"] / "01_reactant.inp"
    r_inp.write_text(
        f"! {args.method} Opt Freq{solv_kw}\n"
        f"%pal nprocs {args.nprocs} end\n%maxcore {args.maxcore}\n"
        f"* xyzfile {args.charge} {args.mult} {r_pre.name}\n",
        encoding="utf-8",
    )

    p_inp = dirs["qc"] / "02_product.inp"
    p_inp.write_text(
        f"! {args.method} Opt Freq{solv_kw}\n"
        f"%pal nprocs {args.nprocs} end\n%maxcore {args.maxcore}\n"
        f"* xyzfile {args.charge} {args.mult} {p_pre.name}\n",
        encoding="utf-8",
    )

    ts_inp = dirs["qc"] / "03_ts.inp"
    if args.ts_guess:
        ts_init = dirs["qc"] / "ts_guess_init.xyz"
        shutil.copy2(args.ts_guess, ts_init)
        ts_inp.write_text(
            f"! {args.method} OptTS Freq{solv_kw}\n"
            f"%pal nprocs {args.nprocs} end\n%maxcore {args.maxcore}\n"
            "%geom\n  Calc_Hess true\n  Recalc_Hess 5\nend\n"
            f"* xyzfile {args.charge} {args.mult} {ts_init.name}\n",
            encoding="utf-8",
        )
    else:
        ts_inp.write_text(
            f"! {args.method} NEB-TS Freq{solv_kw}\n"
            f"%pal nprocs {args.nprocs} end\n%maxcore {args.maxcore}\n"
            f"%neb\n  neb_end_xyzfile \"02_product.xyz\"\n  nimages {args.nimages}\nend\n"
            f"* xyzfile {args.charge} {args.mult} 01_reactant.xyz\n",
            encoding="utf-8",
        )

    r_res = p_res = ts_res = irc_res = None
    barriers = {}
    pes_csv = dirs["origin"] / f"{args.name}_pes_profile.csv"

    if not args.dry_run:
        r_res = run_orca7(r_inp)
        p_res = run_orca7(p_inp)
        # Ensure NEB endpoint xyz files exist even if single-point/fallback
        if not (dirs["qc"] / "01_reactant.xyz").is_file():
            shutil.copy2(r_pre, dirs["qc"] / "01_reactant.xyz")
        if not (dirs["qc"] / "02_product.xyz").is_file():
            shutil.copy2(p_pre, dirs["qc"] / "02_product.xyz")

        ts_res = run_orca7(ts_inp)

        for label, src_xyz in [
            ("reactant", dirs["qc"] / "01_reactant.xyz"),
            ("ts", dirs["qc"] / "03_ts.xyz"),
            ("product", dirs["qc"] / "02_product.xyz"),
        ]:
            if src_xyz.is_file():
                shutil.copy2(src_xyz, dirs["vesta"] / f"{args.name}_{label}.xyz")
                shutil.copy2(src_xyz, dirs["blender"] / f"{args.name}_{label}.xyz")

        if args.irc and ts_res.get("normal_termination") and (dirs["qc"] / "03_ts.xyz").is_file():
            irc_inp = dirs["qc"] / "04_irc.inp"
            irc_inp.write_text(
                f"! {args.method} IRC{solv_kw}\n"
                f"%pal nprocs {args.nprocs} end\n%maxcore {args.maxcore}\n"
                "%irc\n  MaxIter 40\n  InitHess read\n  Hess_Filename \"03_ts.hess\"\nend\n"
                f"* xyzfile {args.charge} {args.mult} 03_ts.xyz\n",
                encoding="utf-8",
            )
            irc_res = run_orca7(irc_inp)

        # Compute PES barriers (dE & dG)
        def _get_g(res):
            if not res:
                return None
            return (res.get("thermochemistry_hartree") or {}).get("final_gibbs_free_energy")

        e_r, e_ts, e_p = (
            r_res.get("final_energy_hartree"),
            ts_res.get("final_energy_hartree"),
            p_res.get("final_energy_hartree"),
        )
        g_r, g_ts, g_p = _get_g(r_res), _get_g(ts_res), _get_g(p_res)
        if None not in (e_r, e_ts, e_p):
            barriers["dE_barrier_kcal"] = round((e_ts - e_r) * HARTREE_TO_KCAL, 3)
            barriers["dE_rxn_kcal"] = round((e_p - e_r) * HARTREE_TO_KCAL, 3)
        if None not in (g_r, g_ts, g_p):
            barriers["dG_barrier_kcal"] = round((g_ts - g_r) * HARTREE_TO_KCAL, 3)
            barriers["dG_barrier_ev"] = round((g_ts - g_r) * HARTREE_TO_EV, 4)
            barriers["dG_rxn_kcal"] = round((g_p - g_r) * HARTREE_TO_KCAL, 3)
            barriers["dG_rxn_ev"] = round((g_p - g_r) * HARTREE_TO_EV, 4)

            with open(pes_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["step", "state", "rel_dG_kcal_mol", "rel_dG_ev", "abs_G_hartree"])
                w.writerow([0, "Reactant", "0.000", "0.0000", f"{g_r:.8f}"])
                w.writerow([1, "TS", f"{barriers['dG_barrier_kcal']:.3f}", f"{barriers['dG_barrier_ev']:.4f}", f"{g_ts:.8f}"])
                w.writerow([2, "Product", f"{barriers['dG_rxn_kcal']:.3f}", f"{barriers['dG_rxn_ev']:.4f}", f"{g_p:.8f}"])

    summary = {
        "workflow": "WF4_Reaction_TS_Barrier",
        "name": args.name,
        "mlip_preopt": model_label,
        "dry_run": args.dry_run,
        "inputs": {"reactant": str(r_inp), "product": str(p_inp), "ts": str(ts_inp)},
        "reactant_orca": r_res,
        "product_orca": p_res,
        "ts_orca": ts_res,
        "irc_orca": irc_res,
        "barriers": barriers,
        "origin_pes_csv": str(pes_csv) if pes_csv.is_file() else None,
    }
    (dirs["root"] / "wf4_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        f"# WF4 Reaction TS & Energy Barrier Report: `{args.name}`",
        "",
        f"- **Method**: ORCA 7.0 `{args.method}{solv_kw}` ({'OptTS' if args.ts_guess else f'NEB-TS ({args.nimages} images)'})",
        f"- **MLIP Endpoint Pre-Opt**: `{model_label}`",
        f"- **Dry Run**: `{args.dry_run}`",
    ]
    if barriers:
        md += [
            "",
            "## Energetics Summary",
            f"- Activation Barrier `dG‡`: **`{barriers.get('dG_barrier_kcal')}` kcal/mol** (`{barriers.get('dG_barrier_ev')}` eV)",
            f"- Reaction Free Energy `dG_rxn`: **`{barriers.get('dG_rxn_kcal')}` kcal/mol** (`{barriers.get('dG_rxn_ev')}` eV)",
            f"- TS Imaginary Freq Count: `{ts_res.get('imaginary_freq_count')}` (lowest = `{ts_res.get('lowest_freq_cm1')}` cm^-1)",
            f"- Origin PES Table: `{pes_csv}`",
        ]
    (dirs["root"] / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
