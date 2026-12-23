#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Portable multi-software toolchain registry, standardized workspace scaffolding,
MLIP/ORCA/Gaussian helpers, and visualization/report utilities.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# Physical constants
BOHR_TO_ANG = 0.529177210903
HARTREE_TO_EV = 27.211386245988
HARTREE_TO_KCAL = 627.5094740631
EV_TO_KCAL = 23.060547830619
HARTREE_PER_BOHR_TO_EV_PER_ANG = HARTREE_TO_EV / BOHR_TO_ANG
KB_EV = 8.617333262e-5
E_CHARGE_C = 1.602176634e-19
KB_J = 1.380649e-23

MACE_OFF_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}


def _which_or_env(env_key: str, names: list[str]) -> str:
    val = os.environ.get(env_key)
    if val:
        return val
    for n in names:
        hit = shutil.which(n)
        if hit:
            return hit
    return ""


def _dir_or_which_parent(env_key: str, bin_names: list[str]) -> str:
    val = os.environ.get(env_key)
    if val:
        return val
    for n in bin_names:
        hit = shutil.which(n)
        if hit:
            return str(Path(hit).parent)
    return ""


def get_tools() -> dict[str, str]:
    is_win = sys.platform == "win32"
    return {
        "ai4s_root": os.environ.get("AI4S_ROOT", ""),
        "orca_dir": _dir_or_which_parent("ORCA_DIR", ["orca.exe" if is_win else "orca"]),
        "msmpi_bin": os.environ.get(
            "MSMPI_BIN",
            r"C:\Program Files\Microsoft MPI\Bin" if is_win else "",
        ),
        "g09_dir": _dir_or_which_parent("GAUSS_EXEDIR", ["g16.exe", "g09.exe"] if is_win else ["g16", "g09"]),
        "g09_scrdir": os.environ.get("GAUSS_SCRDIR", ""),
        "vesta_exe": _which_or_env("VESTA_EXE", ["VESTA.exe", "VESTA"] if is_win else ["VESTA", "vesta"]),
        "origin_exe": _which_or_env("ORIGIN_EXE", ["Origin64.exe"]),
        "blender_exe": _which_or_env("BLENDER_EXE", ["blender.exe" if is_win else "blender"]),
        "matlab_exe": _which_or_env("MATLAB_EXE", ["matlab.exe" if is_win else "matlab"]),
        "deliver_root": os.environ.get("AI4S_DELIVER_ROOT", ""),
    }


TOOLS = get_tools()


def setup_ai4s_env() -> str | None:
    """Redirect MLIP/PyTorch caches under AI4S_ROOT when set (before heavy imports)."""
    root = os.environ.get("AI4S_ROOT")
    if not root:
        return None
    cache = os.path.join(root, "cache")
    tmp = os.path.join(root, "tmp")
    os.makedirs(tmp, exist_ok=True)
    os.environ.setdefault("PIP_CACHE_DIR", os.path.join(cache, "pip"))
    os.environ.setdefault("UV_CACHE_DIR", os.path.join(cache, "uv"))
    os.environ.setdefault("TORCH_HOME", os.path.join(cache, "torch"))
    os.environ.setdefault("HF_HOME", os.path.join(cache, "huggingface"))
    os.environ.setdefault("XDG_CACHE_HOME", os.path.join(cache, "xdg"))
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(cache, "matplotlib"))
    os.environ.setdefault("TEMP", tmp)
    os.environ.setdefault("TMP", tmp)
    return root


def resolve_outdir(outdir: str | Path | None, name: str) -> Path:
    """Resolve output directory: explicit --outdir, else AI4S_DELIVER_ROOT/<name>, else ./projects/<name>."""
    if outdir and str(outdir).strip():
        return Path(outdir).resolve()
    deliver_root = os.environ.get("AI4S_DELIVER_ROOT")
    if deliver_root:
        p = Path(deliver_root)
        if (not p.drive) or Path(p.drive + "\\").exists():
            p.mkdir(parents=True, exist_ok=True)
            return (p / name).resolve()
        print(f"[Warn] AI4S_DELIVER_ROOT '{deliver_root}' unavailable; falling back to './projects/{name}'.")
    fb = Path.cwd() / "projects" / name
    fb.mkdir(parents=True, exist_ok=True)
    return fb.resolve()


def init_project_dirs(outdir: str | Path) -> dict[str, Path]:
    """Create standardized 5-stage project folder tree."""
    root = Path(outdir).resolve()
    dirs = {
        "root": root,
        "mlip": root / "01_mlip",
        "qc": root / "02_qc",
        "vesta": root / "03_viz_vesta",
        "origin": root / "04_plots_origin",
        "blender": root / "05_render_blender",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def choose_model_for_symbols(model_spec: str, symbols: list[str]) -> str:
    elem_set = set(symbols)
    spec = model_spec.strip().lower()
    if spec == "auto":
        return "mace-off-medium" if elem_set.issubset(MACE_OFF_ELEMENTS) else "mace-mp-small"
    if spec.startswith("mace-off") and not elem_set.issubset(MACE_OFF_ELEMENTS):
        unsupported = sorted(elem_set - MACE_OFF_ELEMENTS)
        print(f"[Warn] '{model_spec}' does not cover {unsupported}; falling back to 'mace-mp-small'.")
        return "mace-mp-small"
    return model_spec


def load_mlip_calculator(
    model_spec: str = "auto",
    device: str = "auto",
    dtype: str = "float64",
    symbols: list[str] | None = None,
):
    setup_ai4s_env()
    import torch

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    resolved = choose_model_for_symbols(model_spec, symbols or [])
    key = resolved.strip().lower()

    if key in ("mace-off-small", "mace-off-medium", "mace-off-large"):
        from mace.calculators import mace_off
        size = key.split("-")[-1]
        return mace_off(model=size, device=dev, default_dtype=dtype), f"MACE-OFF23-{size}", dev

    if key in ("mace-mp-small", "mace-mp-medium", "mace-mp-large"):
        from mace.calculators import mace_mp
        size = key.split("-")[-1]
        return mace_mp(model=size, device=dev, default_dtype=dtype), f"MACE-MP-0-{size}", dev

    if key == "chgnet":
        from chgnet.model import CHGNet, CHGNetCalculator
        model = CHGNet.load(model_name="0.3.0", use_device=dev, verbose=False)
        return CHGNetCalculator(model=model, use_device=dev, on_isolated_atoms="ignore"), "CHGNet-0.3.0", dev

    p = Path(resolved)
    if p.is_file():
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=str(p), device=dev, default_dtype=dtype), f"MACE-custom({p.name})", dev

    raise ValueError(f"Unknown MLIP model '{model_spec}'.")


def atoms_from_smiles(smiles: str, seed: int = 42):
    setup_ai4s_env()
    import numpy as np
    from ase import Atoms
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError(f"RDKit 3D embedding failed for: {smiles}")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    conf = mol.GetConformer()
    syms = [a.GetSymbol() for a in mol.GetAtoms()]
    pos = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)
    pos -= pos.mean(axis=0)
    return Atoms(symbols=syms, positions=pos)


def write_plain_xyz(path: str | Path, atoms, comment: str = "Generated by battery-ai4s-workflows") -> Path:
    """Write strict 4-column standard XYZ (Elem X Y Z) compatible with ORCA * xyzfile."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(len(atoms)), comment]
    for sym, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.get_positions()):
        lines.append(f"{sym:<2s} {x:16.10f} {y:16.10f} {z:16.10f}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def check_electron_parity(atomic_numbers: list[int], charge: int, mult: int) -> None:
    if mult < 1:
        raise ValueError(f"Multiplicity must be >= 1, got {mult}")
    n_elec = int(sum(atomic_numbers)) - int(charge)
    if n_elec < 0 or (n_elec % 2) != ((mult - 1) % 2):
        raise ValueError(
            f"Electron parity mismatch: electrons={n_elec} (charge={charge}), mult={mult}."
        )


def read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def _orca_bin(name: str) -> Path:
    tools = get_tools()
    if not tools["orca_dir"]:
        raise FileNotFoundError("ORCA_DIR not set and 'orca' not found on PATH.")
    suffix = ".exe" if sys.platform == "win32" else ""
    return Path(tools["orca_dir"]) / f"{name}{suffix}"


def _orca_env() -> dict[str, str]:
    tools = get_tools()
    env = os.environ.copy()
    sep = ";" if sys.platform == "win32" else ":"
    prefix = [p for p in (tools["orca_dir"], tools["msmpi_bin"]) if p]
    if tools["orca_dir"]:
        env["ORCA_DIR"] = tools["orca_dir"]
    if prefix:
        env["PATH"] = sep.join(prefix) + sep + env.get("PATH", "")
    if sys.platform != "win32":
        lib_parts = []
        if tools["orca_dir"]:
            lib_parts.append(tools["orca_dir"])
        mpi_dir = os.environ.get("OPENMPI_DIR")
        if mpi_dir:
            lib_parts.append(os.path.join(mpi_dir, "lib"))
            env["PATH"] = os.path.join(mpi_dir, "bin") + ":" + env.get("PATH", "")
        if lib_parts:
            cur_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(lib_parts) + (f":{cur_ld}" if cur_ld else "")
    return env


def run_orca7(
    inp_path: str | Path,
    out_path: str | Path | None = None,
    max_total_mem_mb: int = 12000,
    export_json: bool = False,
    export_molden: bool = False,
) -> dict[str, Any]:
    """Execute full-path ORCA 7.0 with MPI PATH and clean binary UTF-8/ASCII redirection."""
    orca_exe = _orca_bin("orca")
    if not orca_exe.is_file():
        raise FileNotFoundError(f"ORCA executable not found: {orca_exe}")

    inp = Path(inp_path).resolve()
    out = Path(out_path).resolve() if out_path else inp.with_suffix(".out")
    raw = inp.read_text(encoding="utf-8", errors="replace")

    m_pal = re.search(r"%pal\b.*?nprocs\s+(\d+)", raw, re.I | re.S)
    nprocs = int(m_pal.group(1)) if m_pal else 1
    m_mem = re.search(r"^\s*%maxcore\s+(\d+)", raw, re.I | re.M)
    maxcore = int(m_mem.group(1)) if m_mem else 1024
    if nprocs * maxcore > max_total_mem_mb:
        raise ValueError(
            f"ORCA memory check failed: nprocs({nprocs}) * maxcore({maxcore} MB) > {max_total_mem_mb} MB."
        )

    env = _orca_env()
    with open(out, "wb") as fout:
        proc = subprocess.run(
            [str(orca_exe), str(inp)],
            stdout=fout,
            stderr=subprocess.STDOUT,
            cwd=str(inp.parent),
            env=env,
        )

    summary = parse_orca7_out(out)
    summary["exit_code"] = proc.returncode
    summary["json_path"] = None
    summary["molden_path"] = None

    gbw = inp.with_suffix(".gbw")
    if export_json and gbw.is_file():
        jexe = _orca_bin("orca_2json")
        if jexe.is_file():
            subprocess.run([str(jexe), str(gbw)], cwd=str(inp.parent), env=env, capture_output=True)
            jpath = inp.with_suffix(".json")
            if jpath.is_file():
                summary["json_path"] = str(jpath)

    if export_molden and gbw.is_file():
        mexe = _orca_bin("orca_2mkl")
        if mexe.is_file():
            subprocess.run([str(mexe), inp.stem, "-molden"], cwd=str(inp.parent), env=env, capture_output=True)
            mpath = inp.with_name(inp.stem + ".molden.input")
            if mpath.is_file():
                summary["molden_path"] = str(mpath)

    return summary


def parse_orca7_out(out_path: str | Path) -> dict[str, Any]:
    p = Path(out_path)
    if not p.is_file():
        return {"file": str(p), "normal_termination": False}
    text = read_text_auto(p)

    res: dict[str, Any] = {
        "file": str(p),
        "orca_version": None,
        "normal_termination": "****ORCA TERMINATED NORMALLY****" in text,
        "parallel_procs": 1,
        "final_energy_hartree": None,
        "final_energy_ev": None,
        "opt_converged": None,
        "frequencies_cm1": [],
        "imaginary_freq_count": 0,
        "lowest_freq_cm1": None,
        "thermochemistry_hartree": {},
        "homo_idx": None,
        "lumo_idx": None,
        "homo_ev": None,
        "lumo_ev": None,
        "homo_lumo_gap_ev": None,
        "total_run_time": None,
    }

    vm = re.search(r"Program Version\s+([\d.]+)", text)
    if vm:
        res["orca_version"] = vm.group(1)
    pm = re.search(r"Program running with\s+(\d+)\s+parallel MPI-processes", text)
    if pm:
        res["parallel_procs"] = int(pm.group(1))
    sps = re.findall(r"FINAL SINGLE POINT ENERGY\s+([-+]?\d+\.\d+)", text)
    if sps:
        e_ha = float(sps[-1])
        res["final_energy_hartree"] = e_ha
        res["final_energy_ev"] = round(e_ha * HARTREE_TO_EV, 6)
    if "GEOMETRY OPTIMIZATION CYCLE" in text:
        res["opt_converged"] = ("THE OPTIMIZATION HAS CONVERGED" in text) or ("HURRAY" in text)

    vblocks = re.findall(r"VIBRATIONAL FREQUENCIES\s*\n-+\s*\n(.*?)(?:\n\n|\n-{5,})", text, re.S)
    if vblocks:
        freqs = [
            float(m.group(1))
            for m in re.finditer(r"^\s*\d+:\s+([-+]?\d+\.\d+)\s+cm\*\*-1", vblocks[-1], re.M)
            if abs(float(m.group(1))) > 1e-3
        ]
        if freqs:
            res["frequencies_cm1"] = freqs[:12]
            res["imaginary_freq_count"] = sum(1 for f in freqs if f < 0.0)
            res["lowest_freq_cm1"] = min(freqs)

    for key, pat in {
        "zpe": r"Zero point energy\s+\.\.\.\s+([-+]?\d+\.\d+)\s+Eh",
        "total_thermal_energy": r"Total thermal energy\s+([-+]?\d+\.\d+)\s+Eh",
        "total_enthalpy": r"Total Enthalpy\s+\.\.\.\s+([-+]?\d+\.\d+)\s+Eh",
        "final_gibbs_free_energy": r"Final Gibbs free energy\s+\.\.\.\s+([-+]?\d+\.\d+)\s+Eh",
    }.items():
        ms = re.findall(pat, text)
        if ms:
            res["thermochemistry_hartree"][key] = float(ms[-1])

    oblocks = re.findall(r"ORBITAL ENERGIES\s*\n-+\s*\n(.*?)(?:\n\s*\*+|\n\n\s*[A-Z])", text, re.S)
    if oblocks:
        last_occ = None
        first_virt = None
        for ln in oblocks[-1].splitlines():
            m = re.match(r"^\s*(\d+)\s+([012]\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)", ln)
            if m:
                idx, occ, e_ev = int(m.group(1)), float(m.group(2)), float(m.group(4))
                if occ > 0.5:
                    last_occ = (idx, e_ev)
                    first_virt = None
                elif last_occ is not None and first_virt is None:
                    first_virt = (idx, e_ev)
                    break
        if last_occ:
            res["homo_idx"], res["homo_ev"] = last_occ
        if first_virt:
            res["lumo_idx"], res["lumo_ev"] = first_virt
        if last_occ and first_virt:
            res["homo_lumo_gap_ev"] = round(first_virt[1] - last_occ[1], 4)

    rt = re.search(r"TOTAL RUN TIME:\s*(.+)", text)
    if rt:
        res["total_run_time"] = rt.group(1).strip()
    return res


def export_orca_cubes(
    gbw_path: Path,
    dest_dir: Path,
    homo_idx: int | None = None,
    lumo_idx: int | None = None,
    grid: int = 80,
) -> list[str]:
    """Generate Gaussian .cube files (ElDens, HOMO, LUMO) via ORCA 7.0 native %plots block."""
    orca_exe = _orca_bin("orca")
    xyz_path = gbw_path.with_suffix(".xyz")
    if not orca_exe.is_file() or not gbw_path.is_file():
        return []

    charge, mult = 0, 1
    sib_inp = gbw_path.with_suffix(".inp")
    method_line = "r2SCAN-3c"
    xyz_ref = xyz_path.name if xyz_path.is_file() else None
    if sib_inp.is_file():
        sib_txt = sib_inp.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"\*\s*xyzfile\s+([-+]?\d+)\s+(\d+)\s+(\S+)", sib_txt, re.I)
        if m:
            charge, mult = int(m.group(1)), int(m.group(2))
            if xyz_ref is None:
                xyz_ref = m.group(3)
        for ln in sib_txt.splitlines():
            if ln.strip().startswith("!"):
                toks = [t for t in ln.strip()[1:].split() if t.lower() not in ("opt", "freq", "engrad", "optts", "neb-ts", "irc")]
                if toks:
                    method_line = " ".join(toks)
                break
    if not xyz_ref:
        return []

    plot_lines = [
        f"! {method_line} MORead NoIter",
        f'%moinp "{gbw_path.name}"',
        "%plots",
        f"  dim1 {grid}",
        f"  dim2 {grid}",
        f"  dim3 {grid}",
        "  Format Gaussian_Cube",
        f'  ElDens("{gbw_path.stem}_density.cube");',
    ]
    if homo_idx is not None:
        plot_lines.append(f'  MO("{gbw_path.stem}_homo.cube", {homo_idx}, 0);')
    if lumo_idx is not None:
        plot_lines.append(f'  MO("{gbw_path.stem}_lumo.cube", {lumo_idx}, 0);')
    plot_lines.append("end")
    plot_lines.append(f"* xyzfile {charge} {mult} {xyz_ref}")

    plot_inp = gbw_path.parent / f"{gbw_path.stem}_cubes.inp"
    plot_out = gbw_path.parent / f"{gbw_path.stem}_cubes.out"
    plot_inp.write_text("\n".join(plot_lines) + "\n", encoding="utf-8")

    with open(plot_out, "wb") as fout:
        subprocess.run(
            [str(orca_exe), str(plot_inp)],
            stdout=fout,
            stderr=subprocess.STDOUT,
            cwd=str(gbw_path.parent),
            env=_orca_env(),
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    created = []
    for cname in (f"{gbw_path.stem}_density.cube", f"{gbw_path.stem}_homo.cube", f"{gbw_path.stem}_lumo.cube"):
        src_c = gbw_path.parent / cname
        if src_c.is_file() and src_c.stat().st_size > 0:
            dst_c = dest_dir / cname
            if dst_c.exists():
                dst_c.unlink()
            src_c.replace(dst_c)
            created.append(str(dst_c))
    return created


def export_orca_spectrum(
    out_path: Path,
    dest_dir: Path,
    spec_type: str = "IR",
    x0: int = 400,
    x1: int = 4000,
    width: float = 15.0,
) -> Path | None:
    """Broaden ORCA stick spectrum using orca_mapspc and write .dat + Origin-ready .csv."""
    map_exe = _orca_bin("orca_mapspc")
    if not map_exe.is_file() or not out_path.is_file():
        return None

    subprocess.run(
        [str(map_exe), str(out_path), spec_type, f"-x0{x0}", f"-x1{x1}", f"-w{width}"],
        cwd=str(out_path.parent),
        env=_orca_env(),
        capture_output=True,
        text=True,
    )
    dat_cand = out_path.parent / f"{out_path.name}.{spec_type.lower()}.dat"
    if not dat_cand.is_file():
        return None

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_dat = dest_dir / dat_cand.name
    if dest_dat.exists():
        dest_dat.unlink()
    dat_cand.replace(dest_dat)

    csv_path = dest_dir / f"{out_path.stem}_{spec_type.lower()}_spectrum.csv"
    csv_lines = ["wavenumber_cm1,intensity"]
    for ln in dest_dat.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) >= 2:
            csv_lines.append(f"{parts[0]},{parts[1]}")
    csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    return csv_path


def launch_vesta(file_path: str | Path) -> bool:
    vesta = get_tools()["vesta_exe"]
    if not vesta or not Path(vesta).is_file():
        return False
    subprocess.Popen([vesta, str(Path(file_path).resolve())])
    return True
