#!/usr/bin/env python3
"""Shared utilities for all five GPU4PySCF redox stages.

State naming uses reference charge state Q, reduction Q-1, and oxidation Q+1.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from pyscf import dft, gto

SCHEMA_VERSION = 1
HARTREE2EV = 27.211386245988

# EC SMD descriptors: [n, n25, alpha, beta, gamma, epsilon, phi, psi]
EC_SMD_DESCRIPTORS = [1.415, 1.415, 0.0, 0.735, 20.2, 18.5, 0.0, 0.0]
EC_SMD_PLACEHOLDER_NAME = "acetonitrile"

# IEF-PCM defaults (used when --solvent-model pcm is selected)
PCM_DEFAULT_METHOD = "IEF-PCM"
PCM_DEFAULT_EPS = 20.0
PCM_DEFAULT_LEBEDEV_ORDER = 29

# "level" tags what tier of the pipeline a settings dict belongs to. Stages 3/4/5
# use this (not the literal xc/basis strings) to check that the "final energy"
# settings handed to them by stage 2 are actually the large-basis final level,
# so xc/basis can be overridden per run (see --xc/--basis) without duplicating
# the whole codebase per method (e.g. PySCF_B3LYP_6-311Gdp/).
OPT_SETTINGS: Dict[str, Any] = {
    "xc": "wb97x-d3bj",
    "basis": "def2-svpd",
    "grid_level": 3,
    "conv_tol": 1e-5,
    "max_cycle": 100,
    "max_geometry_steps": 200,
    "solvent": "IEF-PCM",
    "solvent_eps": 18.5,
    "level": "geometry",
}


def load_json(path: os.PathLike[str] | str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        obj = json.load(handle)
    if not isinstance(obj, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return obj


def atomic_write_json(path: os.PathLike[str] | str, data: Mapping[str, Any]) -> None:
    """Write JSON atomically so an interrupted job does not leave a valid-looking file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=target.parent, delete=False, suffix=".tmp"
    ) as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        temp_name = handle.name
    os.replace(temp_name, target)


def read_xyz(path: os.PathLike[str] | str) -> Tuple[List[str], np.ndarray]:
    with open(path, "r", encoding="utf-8") as handle:
        first = handle.readline().strip()
        if not first:
            raise ValueError(f"Empty XYZ file: {path}")
        natm = int(first)
        handle.readline()
        elems: List[str] = []
        xyz: List[List[float]] = []
        for atom_index in range(natm):
            tokens = handle.readline().split()
            if len(tokens) < 4:
                raise ValueError(
                    f"Malformed XYZ line {atom_index + 3} in {path}: {tokens}"
                )
            elems.append(tokens[0])
            xyz.append([float(tokens[1]), float(tokens[2]), float(tokens[3])])
    return elems, np.asarray(xyz, dtype=float)


def write_xyz(
    path: os.PathLike[str] | str,
    elems: Sequence[str],
    xyz: np.ndarray,
    comment: str = "",
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(f"{len(elems)}\n{comment}\n")
        for element, coord in zip(elems, np.asarray(xyz)):
            handle.write(
                f"{element:<3s} {coord[0]: .10f} {coord[1]: .10f} {coord[2]: .10f}\n"
            )


def append_xyz_frame(
    path: os.PathLike[str] | str,
    elems: Sequence[str],
    xyz: np.ndarray,
    comment: str = "",
) -> None:
    """multi-frame XYZ 궤적 파일에 한 스텝(frame)을 이어붙인다."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(f"{len(elems)}\n{comment}\n")
        for element, coord in zip(elems, np.asarray(xyz)):
            handle.write(
                f"{element:<3s} {coord[0]: .10f} {coord[1]: .10f} {coord[2]: .10f}\n"
            )


def make_trajectory_callback(trajectory_path: os.PathLike[str] | str, tag: str):
    """geomeTRIC ``optimize(..., callback=...)`` 에 넘길 콜백을 생성한다.

    ``pyscf.geomopt.geometric_solver.PySCFEngine.calc_new`` 는 매 스텝마다
    ``self.callback(locals())`` 를 호출하며, 여기서 ``locals()`` 에는 이미
    새 좌표로 갱신된 ``mol`` 객체와 ``energy`` 가 들어 있다. 이를 이용해
    스텝별 geometry를 별도의 multi-frame XYZ 파일에 이어쓴다.

    최적화 시작 전에 기존 궤적 파일이 있으면 삭제하여 재실행 시 이전
    결과와 섞이지 않도록 한다.
    """
    target = Path(trajectory_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    def _callback(envs: Dict[str, Any]) -> None:
        mol = envs.get("mol")
        if mol is None:
            return
        engine = envs.get("self")
        cycle = getattr(engine, "cycle", None)
        energy = envs.get("energy")
        elems = [mol.atom_symbol(i) for i in range(mol.natm)]
        xyz = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=float)
        energy_str = f"{energy:.10f}" if isinstance(energy, (int, float)) else "n/a"
        comment = f"{tag} opt cycle={cycle} energy_Ha={energy_str}"
        append_xyz_frame(target, elems, xyz, comment=comment)

    return _callback



def run_geometry_optimization(
    mf,
    maxsteps: int,
    callback: Optional[Any] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Run a geomeTRIC geometry optimization and require explicit convergence.

    Calling ``pyscf.geomopt.geometric_solver.optimize`` directly and trusting
    its return value is not safe: whether a non-converged run raises depends
    on that function's ``assert_convergence`` default, which has differed
    across pyscf/geomeTRIC versions. This wrapper always reads the
    optimizer's own ``converged`` flag via ``geometric_solver.kernel`` and
    raises explicitly when ``maxsteps`` is reached without convergence, so a
    truncated optimization is never mistaken for a successful one.
    """
    from pyscf.geomopt.geometric_solver import kernel as geometric_kernel

    converged, mol = geometric_kernel(
        mf,
        assert_convergence=False,
        callback=callback,
        maxsteps=int(maxsteps),
    )
    info = {"converged": bool(converged), "maxsteps": int(maxsteps)}
    if not converged:
        raise RuntimeError(
            f"Geometry optimization did not converge within {maxsteps} steps "
            "(geomeTRIC reported converged=False)."
        )
    return mol, info


def file_sha256(path: os.PathLike[str] | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry_sha256(elems: Sequence[str], xyz: np.ndarray) -> str:
    """Hash elements and coordinates rounded tightly enough to detect geometry changes."""
    payload = {
        "elements": list(elems),
        "xyz_angstrom": np.round(np.asarray(xyz, dtype=float), 10).tolist(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def settings_signature(settings: Mapping[str, Any]) -> str:
    encoded = json.dumps(dict(settings), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def resolve_path(path_value: str, metadata_path: os.PathLike[str] | str) -> str:
    path = Path(os.path.expandvars(os.path.expanduser(path_value)))
    if not path.is_absolute():
        path = Path(metadata_path).resolve().parent / path
    return str(path.resolve())


def infer_lowest_spin(elems: Sequence[str], charge: int) -> int:
    """Infer the lowest parity-compatible 2S value for ordinary electrolyte clusters."""
    electron_count = sum(gto.charge(symbol) for symbol in elems) - int(charge)
    if electron_count < 0:
        raise ValueError(f"Negative electron count inferred for charge {charge}")
    return int(electron_count % 2)


def validate_charge_spin(elems: Sequence[str], charge: int, spin: int) -> None:
    electron_count = sum(gto.charge(symbol) for symbol in elems) - int(charge)
    if spin < 0:
        raise ValueError(f"spin=2S must be non-negative, got {spin}")
    if spin > electron_count:
        raise ValueError(f"spin={spin} exceeds electron count={electron_count}")
    if (electron_count - spin) % 2 != 0:
        raise ValueError(
            f"Incompatible electron parity: electrons={electron_count}, charge={charge}, spin={spin}"
        )


def is_extremizing_direction(reference_charge: int, mode: str) -> bool:
    """Return True when applying ``mode`` pushes the cluster further from neutral.

    Reducing an already-anionic cluster (Q<0) or oxidizing an already-cationic
    cluster (Q>0) drives the total charge to a more extreme value rather than
    back toward neutrality.  Those are exactly the cases where an extra electron
    has no low-lying orbital to occupy (or a bonding electron is stripped),
    so SCF/geometry convergence is fragile and the optimizer can settle into a
    fragmented (bond-broken) structure that still looks "converged".

    Q==0 is never extremizing: reduction/oxidation of a neutral cluster is the
    ordinary redox direction.  Callers gate these directions behind an explicit
    opt-in (``--allow-extreme-charge``) instead of running them by default.
    """
    if mode == "reduction":
        return int(reference_charge) < 0
    if mode == "oxidation":
        return int(reference_charge) > 0
    raise ValueError(f"mode must be 'reduction' or 'oxidation', got {mode!r}")


# Cordero et al. (2008) covalent radii in Angstrom for the elements that occur
# in Li/PF6/carbonate electrolyte clusters.  Used only for the pre/post
# geometry-optimization connectivity check, so a small table plus a fallback
# is sufficient.
COVALENT_RADII_ANGSTROM: Dict[str, float] = {
    "H": 0.31, "Li": 1.28, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66,
    "F": 0.57, "Na": 1.66, "P": 1.07, "S": 1.05, "Cl": 1.02, "K": 2.03,
}
DEFAULT_COVALENT_RADIUS_ANGSTROM = 0.77
BOND_DETECTION_TOLERANCE = 1.3
# Alkali cations coordinate ionically (Li+...O ~2.0 A); their "contacts" shift
# every relaxation without any covalent bond breaking.  Excluding them from the
# connectivity check keeps the intact flag focused on the covalent framework
# (P-F cleavage, carbonate ring opening) instead of firing on Li coordination.
NON_COVALENT_CENTER_ELEMENTS = {"Li", "Na", "K"}


def detect_covalent_bonds(
    elems: Sequence[str],
    xyz: np.ndarray,
    tolerance: float = BOND_DETECTION_TOLERANCE,
) -> set:
    """Return the set of (i, j) atom-index pairs judged covalently bonded.

    A pair is bonded when its distance is below ``tolerance * (r_i + r_j)``
    using tabulated covalent radii.  Pairs involving an alkali cation
    (:data:`NON_COVALENT_CENTER_ELEMENTS`) are skipped.
    """
    coords = np.asarray(xyz, dtype=float)
    natm = len(elems)
    radii = [COVALENT_RADII_ANGSTROM.get(e, DEFAULT_COVALENT_RADIUS_ANGSTROM) for e in elems]
    bonds = set()
    for i in range(natm):
        if elems[i] in NON_COVALENT_CENTER_ELEMENTS:
            continue
        for j in range(i + 1, natm):
            if elems[j] in NON_COVALENT_CENTER_ELEMENTS:
                continue
            distance = float(np.linalg.norm(coords[i] - coords[j]))
            if distance < tolerance * (radii[i] + radii[j]):
                bonds.add((i, j))
    return bonds


def fragment_integrity_report(
    elems: Sequence[str],
    xyz_initial: np.ndarray,
    xyz_final: np.ndarray,
    tolerance: float = BOND_DETECTION_TOLERANCE,
) -> Dict[str, Any]:
    """Compare covalent connectivity before and after a geometry optimization.

    ``intact`` is True only when no covalent bond present in the initial
    geometry is missing in the final one (no cleavage) and no new covalent bond
    appears (no unexpected bond formation).  This is a cheap screening signal to
    let a human filter out fragmented results before trusting a redox energy; it
    does not attempt to model decomposition chemistry.
    """
    initial_coords = np.asarray(xyz_initial, dtype=float)
    final_coords = np.asarray(xyz_final, dtype=float)
    initial_bonds = detect_covalent_bonds(elems, initial_coords, tolerance)
    final_bonds = detect_covalent_bonds(elems, final_coords, tolerance)
    broken = sorted(initial_bonds - final_bonds)
    formed = sorted(final_bonds - initial_bonds)

    def describe(pair: Tuple[int, int]) -> Dict[str, Any]:
        i, j = pair
        return {
            "atoms": [int(i), int(j)],
            "elements": [elems[i], elems[j]],
            "distance_initial_A": round(float(np.linalg.norm(initial_coords[i] - initial_coords[j])), 4),
            "distance_final_A": round(float(np.linalg.norm(final_coords[i] - final_coords[j])), 4),
        }

    untabulated = sorted({e for e in elems if e not in COVALENT_RADII_ANGSTROM})
    return {
        "intact": len(broken) == 0 and len(formed) == 0,
        "tolerance": float(tolerance),
        "n_bonds_initial": len(initial_bonds),
        "n_bonds_final": len(final_bonds),
        "bonds_broken": [describe(pair) for pair in broken],
        "bonds_formed": [describe(pair) for pair in formed],
        "elements_without_tabulated_radius": untabulated,
        "note": "Alkali cations (Li/Na/K) excluded; ionic coordination is not a covalent bond.",
    }


def _get_first(metadata: Mapping[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        if name in metadata and metadata[name] is not None:
            return metadata[name]
    return None


def normalize_fragment_indices(
    fragments: Any, natm: int
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Normalize common fragment JSON variants to zero-based atom_indices.

    Missing atom mappings are not fatal.  Stage 2 will still save atom-resolved
    populations and report that fragment aggregation was unavailable.
    """
    warnings: List[str] = []
    if not isinstance(fragments, list):
        return [], ["No fragment list was supplied."]

    normalized: List[Dict[str, Any]] = []
    all_indices: List[int] = []
    raw_records: List[Tuple[Dict[str, Any], List[int]]] = []

    for position, fragment in enumerate(fragments):
        if not isinstance(fragment, dict):
            warnings.append(f"Fragment entry {position} is not a JSON object; skipped.")
            continue

        indices: List[int] = []
        raw_indices = _get_first(fragment, ["atom_indices", "atom_ids", "indices"])
        if isinstance(raw_indices, list):
            for item in raw_indices:
                if isinstance(item, int):
                    indices.append(item)
                elif isinstance(item, dict):
                    value = _get_first(item, ["atom_index", "index", "atom_id"])
                    if value is not None:
                        indices.append(int(value))
        elif isinstance(fragment.get("atoms"), list):
            for item in fragment["atoms"]:
                if isinstance(item, int):
                    indices.append(item)
                elif isinstance(item, dict):
                    value = _get_first(item, ["atom_index", "index", "atom_id"])
                    if value is not None:
                        indices.append(int(value))
        elif "start_atom" in fragment and "end_atom" in fragment:
            indices = list(
                range(int(fragment["start_atom"]), int(fragment["end_atom"]) + 1)
            )

        raw_records.append((fragment, indices))
        all_indices.extend(indices)

    index_base = 0
    if all_indices and 0 not in all_indices and min(all_indices) >= 1 and max(all_indices) == natm:
        index_base = 1
        warnings.append("Fragment atom indices were inferred to be one-based and converted to zero-based.")

    seen_atoms: Dict[int, int] = {}
    for position, (fragment, indices) in enumerate(raw_records):
        converted = sorted(set(int(index) - index_base for index in indices))
        valid: List[int] = []
        for index in converted:
            if not 0 <= index < natm:
                warnings.append(
                    f"Fragment {position} contains out-of-range atom index {index}; ignored."
                )
                continue
            valid.append(index)
            if index in seen_atoms:
                warnings.append(
                    f"Atom {index} occurs in fragments {seen_atoms[index]} and {position}."
                )
            else:
                seen_atoms[index] = position

        normalized.append(
            {
                "fragment_id": fragment.get("fragment_id", position),
                "name": fragment.get("name", fragment.get("fragment_name", f"fragment_{position}")),
                "atom_indices": valid,
            }
        )

    return normalized, warnings


def normalize_metadata(
    metadata: Mapping[str, Any], metadata_path: os.PathLike[str] | str
) -> Dict[str, Any]:
    xyz_value = _get_first(metadata, ["xyz_path", "file", "xyz"])
    if not isinstance(xyz_value, str):
        raise ValueError("Metadata must provide an XYZ path in 'file', 'xyz_path', or 'xyz'.")
    xyz_path = resolve_path(xyz_value, metadata_path)
    elems, xyz = read_xyz(xyz_path)

    q_value = _get_first(metadata, ["reference_charge", "cluster_charge", "charge"])
    if q_value is None:
        raise ValueError("Metadata must provide reference charge Q in cluster_charge/reference_charge.")
    reference_charge = int(q_value)

    spin_value = _get_first(metadata, ["reference_spin", "spin", "neutral_spin"])
    reference_spin_source = "metadata"
    if spin_value is None:
        reference_spin = infer_lowest_spin(elems, reference_charge)
        reference_spin_source = "lowest_parity_inference"
    else:
        reference_spin = int(spin_value)

    reduction_raw = metadata.get("reduction") if isinstance(metadata.get("reduction"), dict) else {}
    oxidation_raw = metadata.get("oxidation") if isinstance(metadata.get("oxidation"), dict) else {}

    reduction_charge = int(reduction_raw.get("charge", reference_charge - 1))
    reduction_spin = reduction_raw.get("spin")
    reduction_spin_source = "metadata"
    if reduction_spin is None:
        reduction_spin = infer_lowest_spin(elems, reduction_charge)
        reduction_spin_source = "lowest_parity_inference"
    reduction_spin = int(reduction_spin)

    oxidation_charge = int(oxidation_raw.get("charge", reference_charge + 1))
    oxidation_spin = oxidation_raw.get("spin")
    oxidation_spin_source = "metadata"
    if oxidation_spin is None:
        oxidation_spin = infer_lowest_spin(elems, oxidation_charge)
        oxidation_spin_source = "lowest_parity_inference"
    oxidation_spin = int(oxidation_spin)

    for charge, spin in [
        (reference_charge, reference_spin),
        (reduction_charge, reduction_spin),
        (oxidation_charge, oxidation_spin),
    ]:
        validate_charge_spin(elems, charge, spin)

    fragments, fragment_warnings = normalize_fragment_indices(metadata.get("fragments"), len(elems))
    tag = str(metadata.get("tag") or Path(xyz_path).stem)

    return {
        "tag": tag,
        "metadata_path": str(Path(metadata_path).resolve()),
        "xyz_path": xyz_path,
        "elements": elems,
        "xyz_angstrom": xyz.tolist(),
        "states": {
            "reference_q": {
                "charge": reference_charge,
                "spin": reference_spin,
                "spin_source": reference_spin_source,
            },
            "reduction_q_minus_1": {
                "charge": reduction_charge,
                "spin": reduction_spin,
                "spin_source": reduction_spin_source,
            },
            "oxidation_q_plus_1": {
                "charge": oxidation_charge,
                "spin": oxidation_spin,
                "spin_source": oxidation_spin_source,
            },
        },
        "fragments": fragments,
        "fragment_warnings": fragment_warnings,
        "source_metadata": dict(metadata),
    }


def build_mol(
    elems: Sequence[str],
    xyz: np.ndarray,
    charge: int,
    spin: int,
    basis: str,
    log_path: Optional[os.PathLike[str] | str] = None,
    verbose: int = 4,
) -> gto.Mole:
    validate_charge_spin(elems, charge, spin)
    atoms = [(element, tuple(map(float, coord))) for element, coord in zip(elems, xyz)]
    kwargs: Dict[str, Any] = {
        "atom": atoms,
        "basis": basis,
        "charge": int(charge),
        "spin": int(spin),
        "unit": "Angstrom",
        "verbose": int(verbose),
    }
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        kwargs["output"] = str(log_path)
    return gto.M(**kwargs)


def make_mf(
    mol: gto.Mole,
    settings: Mapping[str, Any],
    device: str = "gpu",
    solvent_eps: Optional[float] = None,
    solvent_model: str = "smd",
    pcm_method: Optional[str] = None,
    pcm_eps: Optional[float] = None,
    pcm_lebedev_order: Optional[int] = None,
):
    """Build an RKS/UKS object with the configured solvent model.

    ``solvent_model`` selects between the custom EC SMD definition (default,
    used in every stage historically) and IEF-PCM (``"pcm"``). PCM 옵션은
    ``pcm_method`` / ``pcm_eps`` / ``pcm_lebedev_order`` 로 조정할 수 있으며,
    지정하지 않으면 ``PCM_DEFAULT_*`` 상수를 사용한다.
    """
    if device not in {"gpu", "cpu"}:
        raise ValueError(f"device must be 'gpu' or 'cpu', got {device}")
    if solvent_model not in {"smd", "pcm"}:
        raise ValueError(f"solvent_model must be 'smd' or 'pcm', got {solvent_model}")

    if device == "gpu":
        from gpu4pyscf import dft as gdft

        mf = gdft.RKS(mol, xc=str(settings["xc"])) if mol.spin == 0 else gdft.UKS(
            mol, xc=str(settings["xc"])
        )
    else:
        mf = dft.RKS(mol, xc=str(settings["xc"])) if mol.spin == 0 else dft.UKS(
            mol, xc=str(settings["xc"])
        )

    if solvent_model == "smd":
        descriptors = list(EC_SMD_DESCRIPTORS)
        eps = float(solvent_eps if solvent_eps is not None else settings.get("solvent_eps", 18.5))
        descriptors[5] = eps

        # Attach SMD through the SCF object's public API.  Constructing a separate
        # gpu4pyscf SMD object and passing it through ``solvent_obj=`` can trigger
        # attribute-copy warnings when PySCF and GPU4PySCF minor versions expose
        # slightly different PCM/SMD attributes (for example
        # ``surface_discretization_method``).
        mf = mf.SMD(solvent=EC_SMD_PLACEHOLDER_NAME)
        mf.with_solvent.solvent = "ethylene carbonate"
        mf.with_solvent.solvent_descriptors = descriptors
        mf.with_solvent.eps = eps
    else:
        # IEF-PCM: mf.PCM()으로 SCF 객체에 solvent 보정을 부착한 뒤,
        # with_solvent 속성(method/eps/lebedev_order)을 직접 설정한다.
        eps = float(
            pcm_eps
            if pcm_eps is not None
            else (solvent_eps if solvent_eps is not None else PCM_DEFAULT_EPS)
        )
        mf = mf.PCM()
        mf.with_solvent.method = str(pcm_method or PCM_DEFAULT_METHOD)
        mf.with_solvent.eps = eps
        mf.with_solvent.lebedev_order = int(
            pcm_lebedev_order if pcm_lebedev_order is not None else PCM_DEFAULT_LEBEDEV_ORDER
        )

    mf.grids.level = int(settings["grid_level"])
    mf.conv_tol = float(settings["conv_tol"])
    mf.max_cycle = int(settings.get("max_cycle", 100))
    mf.direct_scf = True
    return mf


def to_cpu_array(value: Any) -> np.ndarray:
    if hasattr(value, "get"):
        value = value.get()
    return np.asarray(value)


def write_spin_density_cube(
    mf,
    output_path: os.PathLike[str] | str,
    *,
    resolution_bohr: float = 0.25,
    margin_bohr: float = 5.0,
) -> Dict[str, Any]:
    """Write rho_alpha-rho_beta from a converged unrestricted SCF result.

    The GPU density matrices are copied to NumPy before the real-space cube is
    evaluated by PySCF on the CPU.  This does not rerun SCF or geometry
    optimization.  ``resolution_bohr`` and ``margin_bohr`` follow the units of
    :mod:`pyscf.tools.cubegen`.

    Returns diagnostic metadata including the exact AO density-matrix spin
    trace and a numerical integral over the generated cube.
    """
    if not bool(getattr(mf, "converged", False)):
        raise RuntimeError("Cannot write spin density from an unconverged SCF object.")
    if float(resolution_bohr) <= 0.0:
        raise ValueError("resolution_bohr must be positive.")
    if float(margin_bohr) < 0.0:
        raise ValueError("margin_bohr must be non-negative.")

    dm = to_cpu_array(mf.make_rdm1())
    if dm.ndim != 3 or dm.shape[0] != 2:
        raise ValueError(
            "Spin-density cube requires an unrestricted alpha/beta density "
            f"matrix with shape (2, nao, nao); got {dm.shape}."
        )
    dm_alpha = np.asarray(dm[0])
    dm_beta = np.asarray(dm[1])
    spin_dm = dm_alpha - dm_beta

    overlap = to_cpu_array(mf.mol.intor_symmetric("int1e_ovlp"))
    n_alpha = float(np.einsum("ij,ji->", dm_alpha, overlap).real)
    n_beta = float(np.einsum("ij,ji->", dm_beta, overlap).real)
    spin_trace = n_alpha - n_beta

    from pyscf import lib
    from pyscf.dft import numint
    from pyscf.pbc.gto import Cell
    from pyscf.tools import cubegen

    cube_path = Path(output_path)
    cube_path.parent.mkdir(parents=True, exist_ok=True)
    cube = cubegen.Cube(
        mf.mol,
        resolution=float(resolution_bohr),
        margin=float(margin_bohr),
    )
    coords = cube.get_coords()
    ngrids = cube.get_ngrids()
    rho_spin = np.empty(ngrids, dtype=float)
    gto_value = "PBCGTOval" if isinstance(mf.mol, Cell) else "GTOval"
    for start, stop in lib.prange(0, ngrids, min(8000, ngrids)):
        ao = mf.mol.eval_gto(gto_value, coords[start:stop])
        rho_spin[start:stop] = numint.eval_rho(mf.mol, ao, spin_dm)
    rho_spin = rho_spin.reshape(cube.nx, cube.ny, cube.nz)
    cube.write(
        rho_spin,
        str(cube_path),
        comment="Spin density rho_alpha-rho_beta in real space (e/Bohr^3)",
    )

    dx = float(cube.xs[1] - cube.xs[0]) if cube.nx > 1 else 1.0
    dy = float(cube.ys[1] - cube.ys[0]) if cube.ny > 1 else 1.0
    dz = float(cube.zs[1] - cube.zs[0]) if cube.nz > 1 else 1.0
    voxel_volume_bohr3 = abs(float(np.linalg.det(cube.box))) * dx * dy * dz
    cube_integral = float(np.sum(rho_spin) * voxel_volume_bohr3)
    positive_integral = float(np.sum(np.clip(rho_spin, 0.0, None)) * voxel_volume_bohr3)
    negative_integral = float(np.sum(np.clip(rho_spin, None, 0.0)) * voxel_volume_bohr3)

    return {
        "status": "written",
        "path": str(cube_path.resolve()),
        "resolution_bohr": float(resolution_bohr),
        "margin_bohr": float(margin_bohr),
        "grid_shape": [int(cube.nx), int(cube.ny), int(cube.nz)],
        "grid_point_count": int(ngrids),
        "voxel_volume_bohr3": voxel_volume_bohr3,
        "n_alpha_from_dm": n_alpha,
        "n_beta_from_dm": n_beta,
        "spin_trace_from_dm": spin_trace,
        "expected_spin_trace": float(mf.mol.spin),
        "cube_integral_signed": cube_integral,
        "cube_integral_positive": positive_integral,
        "cube_integral_negative": negative_integral,
        "cube_integral_absolute": positive_integral - negative_integral,
        "rho_min_e_per_bohr3": float(np.min(rho_spin)),
        "rho_max_e_per_bohr3": float(np.max(rho_spin)),
        "file_size_bytes": int(cube_path.stat().st_size),
    }


def run_scf_with_retry(mf) -> Tuple[float, Dict[str, Any]]:
    """Run SCF once, then retry from the current density with mild stabilization."""
    attempts: List[Dict[str, Any]] = []
    energy = float(mf.kernel())
    attempts.append({
        "attempt": 1,
        "converged": bool(mf.converged),
        "energy_hartree": energy,
        "level_shift": float(getattr(mf, "level_shift", 0.0) or 0.0),
        "damp": float(getattr(mf, "damp", 0.0) or 0.0),
    })
    if mf.converged:
        return energy, {"converged": True, "attempts": attempts}

    dm0 = mf.make_rdm1()
    mf.level_shift = 0.2
    mf.damp = 0.2
    mf.diis_space = max(int(getattr(mf, "diis_space", 8)), 12)
    mf.max_cycle = max(int(getattr(mf, "max_cycle", 100)), 150)
    energy = float(mf.kernel(dm0=dm0))
    attempts.append({
        "attempt": 2,
        "converged": bool(mf.converged),
        "energy_hartree": energy,
        "level_shift": 0.2,
        "damp": 0.2,
    })
    if not mf.converged:
        raise RuntimeError("SCF did not converge after the stabilized retry.")
    return energy, {"converged": True, "attempts": attempts}


def spin_square_summary(mf) -> Optional[Dict[str, float]]:
    if getattr(mf.mol, "spin", 0) == 0:
        return None
    try:
        value = mf.spin_square()
        s2 = float(to_cpu_array(value[0]).reshape(-1)[0])
        multiplicity = float(to_cpu_array(value[1]).reshape(-1)[0])
        return {"s2": s2, "multiplicity_estimate": multiplicity}
    except Exception as exc:  # Diagnostic failure should not discard an energy.
        return {"error": f"{type(exc).__name__}: {exc}"}  # type: ignore[return-value]


def result_failure(
    stage: str,
    tag: str,
    input_path: str,
    started_at: float,
    exc: BaseException,
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "stage": stage,
        "tag": tag,
        "status": "failed",
        "input_path": input_path,
        "wall_time_sec": time.time() - started_at,
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        },
    }



def append_catalog_entry(
    output_dir: os.PathLike[str] | str,
    result: Mapping[str, Any],
    json_path: os.PathLike[str] | str,
) -> None:
    """Append one lookup record to a project-wide calculation catalog.

    This does not change where any stage output lives; it only adds a single
    JSONL line to ``<project_root>/pipeline/catalog.jsonl`` so calculations run
    under different xc/basis/solvent conditions (or different --output-dir
    trees) can be found by ``calc_id`` instead of by reconstructing directory
    paths by hand. ``project_root`` is derived the same way
    ``run_redox_pipeline.py`` derives it (the parent of the stageN
    ``--output-dir``), so standalone stage runs and driver-launched runs land
    in the same catalog file.
    """
    project_root = Path(output_dir).resolve().parent
    catalog_path = project_root / "pipeline" / "catalog.jsonl"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)

    signature_fields = {
        key: value
        for key, value in result.items()
        if key.endswith("_signature") or key.endswith("_sha256")
    }
    calc_id = hashlib.sha256(
        json.dumps(
            {"tag": result.get("tag"), "stage": result.get("stage"), **signature_fields},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()

    entry = {
        "calc_id": calc_id,
        "tag": result.get("tag"),
        "stage": result.get("stage"),
        "status": result.get("status"),
        "output_json_path": str(Path(json_path).resolve()),
        "wall_time_sec": result.get("wall_time_sec"),
        "recorded_at": time.time(),
        **signature_fields,
    }
    integrity = result.get("integrity")
    if isinstance(integrity, Mapping):
        entry["intact"] = integrity.get("intact")
    with open(catalog_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def default_stage_output_dir(stage: int) -> Path:
    """Return the standard project result directory for a stage."""
    if stage not in {1, 2, 3, 4, 5}:
        raise ValueError(f"stage must be 1-5, got {stage}")
    return PROJECT_ROOT / f"results_stage{stage}"


def prepare_result_layout(
    output_dir: os.PathLike[str] | str,
    *,
    include_xyz: bool = False,
    mode: Optional[str] = None,
) -> Dict[str, Path]:
    """Create and return json/logs/(optional xyz) directories.

    Stage 5 passes mode='reduction' or mode='oxidation', yielding
    results_stage5/<mode>/{json,xyz,logs}.
    """
    root = Path(output_dir)
    if mode is not None:
        if mode not in {"reduction", "oxidation"}:
            raise ValueError(f"Unsupported result mode: {mode}")
        root = root / mode
    paths: Dict[str, Path] = {
        "root": root,
        "json": root / "json",
        "logs": root / "logs",
    }
    if include_xyz:
        paths["xyz"] = root / "xyz"
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths
