#!/usr/bin/env python3
"""Stage 2: frontier-orbital screening of the reference charge state Q.

The reference-state total energy produced here is deliberately reused by stages
3, 4, and 5.  Those stages verify the geometry hash and method signature before
using it, so Q is not recalculated unnecessarily.

Production default
------------------
wB97X-D3(BJ)/def2-TZVPD with the requested gas/SMD/PCM phase, explicit
bench-compatible grids, density fitting, and SCF/direct-SCF tolerance 1e-8.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from pyscf.lo import orth

from redox_common import (
    default_stage_output_dir,
    prepare_result_layout,
    HARTREE2EV,
    SCHEMA_VERSION,
    append_catalog_entry,
    atomic_write_json,
    build_mol,
    file_sha256,
    geometry_sha256,
    load_json,
    make_mf,
    read_xyz,
    resolved_method_settings,
    require_execution_backend_match,
    require_software_versions_match,
    result_failure,
    run_scf_with_retry,
    settings_signature,
    spin_square_summary,
    to_cpu_array,
)

# "level": "final" marks this as the large-basis final-energy tier that
# stages 3/4/5 require before reusing reference_energy_hartree. Stages 3/4/5
# check this tag (not a literal basis-name match) so xc/basis can be
# overridden via --xc/--basis without needing a separate duplicated codebase
# per method (see PySCF_B3LYP_6-311Gdp/).
FRONTIER_SETTINGS: Dict[str, Any] = {
    "xc": "wb97x-d3bj",
    "basis": "def2-tzvpd",
    "grid_level": 3,
    "conv_tol": 1e-8,
    "direct_scf_tol": 1e-8,
    "max_cycle": 50,
    "solvent": "IEF-PCM",
    "solvent_eps": 18.5,
    "level": "final",
}


def _phase_contract(method: Mapping[str, Any]) -> Dict[str, Any]:
    """Return only the phase/continuum settings that all tiers must share."""
    model = str(method.get("solvent_model", "")).lower()
    contract: Dict[str, Any] = {
        "phase": method.get("phase"),
        "solvent_model": model,
    }
    if model == "smd":
        for key in (
            "solvent_eps",
            "smd_solvent_name",
            "smd_descriptors",
            "smd_lebedev_order",
        ):
            contract[key] = method.get(key)
    elif model == "pcm":
        for key in ("pcm_method", "pcm_eps", "pcm_lebedev_order"):
            contract[key] = method.get(key)
    elif model != "gas":
        raise RuntimeError(f"Unsupported upstream solvent_model: {model!r}")
    return contract


def _mo_channels(mf) -> List[Dict[str, Any]]:
    """Return MO arrays in a unified restricted/unrestricted representation."""
    energy_raw = mf.mo_energy
    occ_raw = mf.mo_occ
    coeff_raw = mf.mo_coeff

    if isinstance(energy_raw, (tuple, list)):
        energies = [to_cpu_array(value) for value in energy_raw]
    else:
        energy_array = to_cpu_array(energy_raw)
        energies = [energy_array] if energy_array.ndim == 1 else [energy_array[0], energy_array[1]]

    if isinstance(occ_raw, (tuple, list)):
        occupations = [to_cpu_array(value) for value in occ_raw]
    else:
        occ_array = to_cpu_array(occ_raw)
        occupations = [occ_array] if occ_array.ndim == 1 else [occ_array[0], occ_array[1]]

    if isinstance(coeff_raw, (tuple, list)):
        coefficients = [to_cpu_array(value) for value in coeff_raw]
    else:
        coeff_array = to_cpu_array(coeff_raw)
        coefficients = [coeff_array] if coeff_array.ndim == 2 else [coeff_array[0], coeff_array[1]]

    if not (len(energies) == len(occupations) == len(coefficients)):
        raise ValueError("Inconsistent restricted/unrestricted MO array dimensions.")

    labels = ["restricted"] if len(energies) == 1 else ["alpha", "beta"]
    return [
        {
            "label": label,
            "energy": np.asarray(energy, dtype=float),
            "occupation": np.asarray(occ, dtype=float),
            "coefficient": np.asarray(coeff),
        }
        for label, energy, occ, coeff in zip(labels, energies, occupations, coefficients)
    ]


def meta_lowdin_atom_population(
    mol, overlap: np.ndarray, orthogonalizer: np.ndarray, mo_coeff: np.ndarray, mo_index: int
) -> np.ndarray:
    coeff = np.asarray(mo_coeff[:, mo_index])
    coeff_orth = orthogonalizer.T @ overlap @ coeff
    atom_population = np.zeros(mol.natm, dtype=float)
    for atom_index, (_, _, ao_start, ao_stop) in enumerate(mol.aoslice_by_atom()):
        atom_population[atom_index] = float(
            np.sum(np.abs(coeff_orth[ao_start:ao_stop]) ** 2).real
        )
    return atom_population


def aggregate_fragment_population(
    atom_population: np.ndarray, fragments: Sequence[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    total = float(np.sum(atom_population))
    records: List[Dict[str, Any]] = []
    for fragment in fragments:
        indices = [int(index) for index in fragment.get("atom_indices", [])]
        raw_value = float(sum(atom_population[index] for index in indices)) if indices else 0.0
        records.append(
            {
                "fragment_id": fragment.get("fragment_id"),
                "name": fragment.get("name"),
                "atom_indices": indices,
                "population": raw_value,
                "normalized_population": raw_value / total if total > 0 else None,
            }
        )
    return records


def analyze_frontier(mf, fragments: Sequence[Mapping[str, Any]], window: int = 3) -> Dict[str, Any]:
    overlap = to_cpu_array(mf.mol.intor_symmetric("int1e_ovlp"))
    orthogonalizer = to_cpu_array(orth.orth_ao(mf.mol, "meta_lowdin", s=overlap))

    channels_output: List[Dict[str, Any]] = []
    global_homo_candidates: List[Tuple[float, str, int]] = []
    global_lumo_candidates: List[Tuple[float, str, int]] = []

    for channel in _mo_channels(mf):
        energy = channel["energy"]
        occupation = channel["occupation"]
        coefficient = channel["coefficient"]
        occupied = np.where(occupation > 1e-8)[0]
        virtual = np.where(occupation <= 1e-8)[0]
        if occupied.size == 0 or virtual.size == 0:
            raise RuntimeError(f"Cannot identify frontier orbitals for {channel['label']} channel.")

        homo_index = int(occupied[-1])
        lumo_index = int(virtual[0])
        homo_indices = [int(value) for value in occupied[-window:]]
        lumo_indices = [int(value) for value in virtual[:window]]
        global_homo_candidates.append((float(energy[homo_index]), channel["label"], homo_index))
        global_lumo_candidates.append((float(energy[lumo_index]), channel["label"], lumo_index))

        orbital_records: List[Dict[str, Any]] = []
        for kind, indices in [("occupied_frontier", homo_indices), ("virtual_frontier", lumo_indices)]:
            for mo_index in indices:
                atom_pop = meta_lowdin_atom_population(
                    mf.mol, overlap, orthogonalizer, coefficient, mo_index
                )
                total = float(atom_pop.sum())
                orbital_records.append(
                    {
                        "kind": kind,
                        "mo_index": int(mo_index),
                        "energy_hartree": float(energy[mo_index]),
                        "energy_eV": float(energy[mo_index] * HARTREE2EV),
                        "occupation": float(occupation[mo_index]),
                        "atom_population_sum": total,
                        "atom_populations": [
                            {
                                "atom_index": atom_index,
                                "element": mf.mol.atom_symbol(atom_index),
                                "population": float(value),
                                "normalized_population": float(value / total) if total > 0 else None,
                            }
                            for atom_index, value in enumerate(atom_pop)
                        ],
                        "fragment_populations": aggregate_fragment_population(atom_pop, fragments),
                    }
                )

        channels_output.append(
            {
                "label": channel["label"],
                "homo_index": homo_index,
                "lumo_index": lumo_index,
                "homo_energy_eV": float(energy[homo_index] * HARTREE2EV),
                "lumo_energy_eV": float(energy[lumo_index] * HARTREE2EV),
                "gap_eV": float((energy[lumo_index] - energy[homo_index]) * HARTREE2EV),
                "homo_window_indices": homo_indices,
                "lumo_window_indices": lumo_indices,
                "orbitals": orbital_records,
            }
        )

    global_homo = max(global_homo_candidates, key=lambda item: item[0])
    global_lumo = min(global_lumo_candidates, key=lambda item: item[0])
    return {
        "window": int(window),
        "global": {
            "homo": {
                "channel": global_homo[1],
                "mo_index": global_homo[2],
                "energy_hartree": global_homo[0],
                "energy_eV": global_homo[0] * HARTREE2EV,
            },
            "lumo": {
                "channel": global_lumo[1],
                "mo_index": global_lumo[2],
                "energy_hartree": global_lumo[0],
                "energy_eV": global_lumo[0] * HARTREE2EV,
            },
            "gap_eV": (global_lumo[0] - global_homo[0]) * HARTREE2EV,
        },
        "channels": channels_output,
    }


def frontier_screen_q(
    opt_json: str,
    output_dir: str,
    device: str = "gpu",
    solvent_eps: Optional[float] = None,
    window: int = 3,
    solvent_model: str = "smd",
    pcm_method: Optional[str] = None,
    pcm_eps: Optional[float] = None,
    pcm_lebedev_order: Optional[int] = None,
    xc: Optional[str] = None,
    basis: Optional[str] = None,
) -> Dict[str, Any]:
    started_at = time.time()
    opt_result = load_json(opt_json)
    tag = str(opt_result.get("tag", Path(opt_json).stem))
    layout = prepare_result_layout(output_dir)
    json_path = layout["json"] / f"{tag}.frontier_q.json"
    log_path = layout["logs"] / f"{tag}.frontier_q.log"

    settings = dict(FRONTIER_SETTINGS)
    if solvent_eps is not None:
        settings["solvent_eps"] = float(solvent_eps)
    if xc is not None:
        settings["xc"] = str(xc)
    if basis is not None:
        settings["basis"] = str(basis)

    method = resolved_method_settings(
        settings,
        solvent_model=solvent_model,
        solvent_eps=solvent_eps,
        pcm_method=pcm_method,
        pcm_eps=pcm_eps,
        pcm_lebedev_order=pcm_lebedev_order,
    )

    try:
        if opt_result.get("status") != "success":
            raise RuntimeError(f"Stage 1 result is not successful: {opt_json}")
        opt_method = opt_result.get("method")
        opt_method_signature = opt_result.get("method_signature")
        if not isinstance(opt_method, Mapping) or not isinstance(opt_method_signature, str):
            raise RuntimeError("Stage 1 result lacks complete method provenance.")
        if settings_signature(opt_method) != opt_method_signature:
            raise RuntimeError("Stage 1 method payload does not match its stored signature.")
        if _phase_contract(opt_method) != _phase_contract(method):
            raise RuntimeError(
                "Stage 1 and stage 2 phase/continuum settings differ; rerun both stages "
                "with one gas/SMD/PCM contract."
            )
        runtime_versions = require_software_versions_match(
            opt_result.get("software_versions"), source="stage 1 result"
        )
        require_execution_backend_match(
            opt_result.get("device"), device, source="stage 1 result"
        )
        xyz_path = str(opt_result["optimized_xyz_path"])
        elems, xyz = read_xyz(xyz_path)
        geom_hash = geometry_sha256(elems, xyz)
        if geom_hash != opt_result.get("geometry_sha256"):
            raise RuntimeError("Optimized XYZ geometry hash does not match the stage 1 JSON.")

        state = opt_result["reference_state"]
        mol = build_mol(
            elems,
            xyz,
            charge=int(state["charge"]),
            spin=int(state["spin"]),
            basis=str(settings["basis"]),
            log_path=log_path,
        )
        mf = make_mf(
            mol,
            settings=settings,
            device=device,
            solvent_eps=solvent_eps,
            solvent_model=solvent_model,
            pcm_method=pcm_method,
            pcm_eps=pcm_eps,
            pcm_lebedev_order=pcm_lebedev_order,
        )
        energy, scf_summary = run_scf_with_retry(mf)
        frontier = analyze_frontier(mf, opt_result.get("fragments", []), window=window)

        result: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "stage": "stage2_frontier_screen_q",
            "tag": tag,
            "status": "success",
            "input_opt_json": str(Path(opt_json).resolve()),
            "input_opt_json_sha256": file_sha256(opt_json),
            "optimized_xyz_path": str(Path(xyz_path).resolve()),
            "geometry_sha256": geom_hash,
            "reference_state": state,
            "states": opt_result["states"],
            "fragments": opt_result.get("fragments", []),
            "fragment_warnings": opt_result.get("fragment_warnings", []),
            "reference_energy_hartree": float(energy),
            "reference_energy_method": method,
            "reference_energy_method_signature": settings_signature(method),
            "software_versions": runtime_versions,
            "frontier": frontier,
            "scf": scf_summary,
            "spin_square": spin_square_summary(mf),
            "solvent_model": solvent_model,
            "device": device,
            "log_path": str(log_path.resolve()),
            "wall_time_sec": time.time() - started_at,
        }
        atomic_write_json(json_path, result)
        append_catalog_entry(output_dir, result, json_path)
        return result
    except Exception as exc:
        failed = result_failure(
            "stage2_frontier_screen_q", tag, str(Path(opt_json).resolve()), started_at, exc
        )
        atomic_write_json(json_path, failed)
        append_catalog_entry(output_dir, failed, json_path)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calculate frontier orbitals and the reusable reference-state Q energy."
    )
    parser.add_argument("opt_json", help="Stage 1 *.opt_q.json")
    parser.add_argument("--output-dir", default=str(default_stage_output_dir(2)),
                        help="Stage 2 root; files are organized into json/ and logs/")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--solvent-eps", type=float, default=None)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument(
        "--xc",
        default=None,
        help=f"Exchange-correlation functional (default: {FRONTIER_SETTINGS['xc']!r}).",
    )
    parser.add_argument(
        "--basis",
        default=None,
        help=(
            f"Basis set (default: {FRONTIER_SETTINGS['basis']!r}). Use this instead of "
            "duplicating the project directory to run a different xc/basis condition."
        ),
    )
    parser.add_argument(
        "--solvent-model",
        choices=["gas", "smd", "pcm"],
        default="smd",
        help="Solvent model: 'smd' (default, custom EC descriptors) or 'pcm' (IEF-PCM).",
    )
    parser.add_argument(
        "--pcm-method",
        default=None,
        help="PCM variant when --solvent-model pcm is used (default: IEF-PCM).",
    )
    parser.add_argument(
        "--pcm-eps",
        type=float,
        default=None,
        help="Dielectric constant for PCM (default: 20.0).",
    )
    parser.add_argument(
        "--pcm-lebedev-order",
        type=int,
        default=None,
        help="Lebedev grid order for PCM cavity discretization (default: 29).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = frontier_screen_q(
        opt_json=args.opt_json,
        output_dir=args.output_dir,
        device=args.device,
        solvent_eps=args.solvent_eps,
        window=args.window,
        solvent_model=args.solvent_model,
        pcm_method=args.pcm_method,
        pcm_eps=args.pcm_eps,
        pcm_lebedev_order=args.pcm_lebedev_order,
        xc=args.xc,
        basis=args.basis,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
