"""GPU4PySCF backend for the executable pure-EC Born-Haber lane.

NumPy and PySCF are imported lazily so contract-only commands still work on a
machine without the quantum backend. Geometry gradients are hard-gated by SCF
convergence at every geometry evaluation.
"""
from __future__ import annotations
import gc, hashlib, html, importlib.metadata, json, math, os, tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

HARTREE_TO_EV = 27.211386245988

class SCFConvergenceError(RuntimeError):
    def __init__(self, message: str, attempts: Sequence[Mapping[str, Any]], *, context: Mapping[str, Any] | None = None) -> None:
        super().__init__(message); self.attempts = [dict(x) for x in attempts]; self.context = dict(context or {})

class GeometryOptimizationError(RuntimeError):
    """Geometry failure with durable diagnostics for the failure JSON."""
    def __init__(self, message: str, optimization_info: Mapping[str, Any]) -> None:
        super().__init__(message); self.optimization_info = dict(optimization_info)

def _numpy() -> Any:
    import numpy as np
    return np
def to_cpu_array(value: Any) -> Any:
    if hasattr(value, "get"): value = value.get()
    return _numpy().asarray(value)
def release_accelerator_memory() -> None:
    """Release unreachable CPU/GPU objects between large calculation phases."""
    gc.collect()
    try:
        import cupy as cp
    except ImportError:
        return
    try:
        cp.cuda.Stream.null.synchronize()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        # CPU execution and partially initialized CUDA runtimes must remain usable.
        return
def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping): return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [json_safe(v) for v in value]
    if hasattr(value, "get"): value = value.get()
    try:
        np = _numpy()
        if isinstance(value, np.ndarray):
            return {"real": value.real.tolist(), "imag": value.imag.tolist()} if np.iscomplexobj(value) else value.tolist()
        if isinstance(value, np.generic): return value.item()
    except ImportError: pass
    return value
def strict_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    with source.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(f"Non-finite JSON value {token!r} in {source}")))
    if not isinstance(value, dict): raise ValueError(f"JSON root must be an object: {source}")
    return value
def atomic_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True); temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False, suffix=".tmp") as handle:
            json.dump(json_safe(payload), handle, indent=2, ensure_ascii=False, allow_nan=False); handle.write("\n"); temporary = Path(handle.name)
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists(): temporary.unlink()
def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""): digest.update(block)
    return digest.hexdigest()
def canonical_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(json_safe(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
def read_xyz(path: str | Path) -> tuple[list[str], list[list[float]]]:
    source = Path(path)
    with source.open("r", encoding="utf-8-sig") as handle:
        try: natm = int(handle.readline().strip())
        except ValueError as exc: raise ValueError(f"Invalid XYZ atom count: {source}") from exc
        handle.readline(); elements = []; coordinates = []
        for atom_index in range(natm):
            fields = handle.readline().split()
            if len(fields) < 4: raise ValueError(f"Malformed XYZ atom line {atom_index + 3}: {source}")
            elements.append(fields[0][0].upper() + fields[0][1:].lower()); xyz = [float(v) for v in fields[1:4]]
            if not all(math.isfinite(v) for v in xyz): raise ValueError(f"Non-finite XYZ coordinate at atom {atom_index}")
            coordinates.append(xyz)
        if any(line.strip() for line in handle): raise ValueError(f"Unexpected records after {natm} atoms")
    return elements, coordinates
def read_last_xyz_frame(path: str | Path) -> tuple[list[str], list[list[float]]]:
    """Read the final complete frame from a concatenated XYZ trajectory."""
    source = Path(path)
    lines = source.read_text(encoding="utf-8-sig").splitlines()
    offset = 0
    last = None
    while offset < len(lines):
        if not lines[offset].strip():
            offset += 1
            continue
        try:
            natm = int(lines[offset].strip())
        except ValueError as exc:
            if last is not None:
                break
            raise ValueError(f"Invalid trajectory atom count at line {offset + 1}: {source}") from exc
        stop = offset + natm + 2
        if natm <= 0 or stop > len(lines):
            break
        try:
            elements = []
            coordinates = []
            for line_number, line in enumerate(lines[offset + 2:stop], start=offset + 3):
                fields = line.split()
                if len(fields) < 4:
                    raise ValueError(f"Malformed trajectory atom line {line_number}: {source}")
                elements.append(fields[0][0].upper() + fields[0][1:].lower())
                xyz = [float(value) for value in fields[1:4]]
                if not all(math.isfinite(value) for value in xyz):
                    raise ValueError(f"Non-finite trajectory coordinate at line {line_number}: {source}")
                coordinates.append(xyz)
        except (ValueError, OverflowError):
            if last is not None and stop == len(lines):
                break
            raise
        last = (elements, coordinates)
        offset = stop
    if last is None:
        raise ValueError(f"No complete XYZ frame: {source}")
    return last
def write_xyz(path: str | Path, elements: Sequence[str], coordinates: Any, *, comment: str) -> None:
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{len(elements)}\n{comment}\n")
        for element, xyz in zip(elements, to_cpu_array(coordinates)): handle.write(f"{element:<2s} {float(xyz[0]): .12f} {float(xyz[1]): .12f} {float(xyz[2]): .12f}\n")
def atomic_xyz(path: str | Path, elements: Sequence[str], coordinates: Any, *, comment: str) -> None:
    """Atomically replace a single-frame XYZ checkpoint."""
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True); temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False, suffix=".xyz.tmp", newline="\n") as handle:
            handle.write(f"{len(elements)}\n{comment}\n")
            for element, xyz in zip(elements, to_cpu_array(coordinates)):
                handle.write(f"{element:<2s} {float(xyz[0]): .12f} {float(xyz[1]): .12f} {float(xyz[2]): .12f}\n")
            temporary = Path(handle.name)
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists(): temporary.unlink()
def geometry_sha256(elements: Sequence[str], coordinates: Any) -> str:
    np = _numpy(); return canonical_sha256({"elements": list(elements), "coordinates_angstrom": np.round(np.asarray(coordinates, dtype=float), 10).tolist()})
def software_versions() -> dict[str, Any]:
    result = {}
    for name in ("pyscf", "gpu4pyscf", "geometric", "numpy", "cupy-cuda12x"):
        try: result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: result[name] = None
    return result

def run_scf_with_retry(mf: Any, retry: Mapping[str, Any], *, mol: Any | None = None) -> tuple[float, dict[str, Any]]:
    """Converge SCF, stabilize once if needed, then require unshifted cleanup."""
    attempts = []
    def record(number: int, energy: float, purpose: str) -> None:
        attempts.append({"attempt": number, "purpose": purpose, "converged": bool(getattr(mf, "converged", False)), "energy_hartree": float(energy), "level_shift_hartree": float(getattr(mf, "level_shift", 0) or 0), "damping": float(getattr(mf, "damp", 0) or 0), "max_cycle": int(getattr(mf, "max_cycle", 0) or 0), "diis_space": int(getattr(mf, "diis_space", 0) or 0)})
    energy = float(mf(mol) if mol is not None else mf.kernel()); record(1, energy, "physical_unshifted_initial")
    if bool(mf.converged): return energy, {"converged": True, "attempts": attempts}
    dm0 = mf.make_rdm1(); mf.level_shift = float(retry["level_shift_hartree"]); mf.damp = float(retry["damping"])
    mf.diis_space = max(int(getattr(mf, "diis_space", 8) or 8), int(retry["retry_diis_space"])); mf.max_cycle = max(int(getattr(mf, "max_cycle", 50) or 50), int(retry["retry_max_cycle"])); energy = float(mf.kernel(dm0=dm0)); record(2, energy, "stabilized_retry")
    if not bool(mf.converged): raise SCFConvergenceError("SCF did not converge after the stabilized retry", attempts)
    if not bool(retry.get("require_unshifted_cleanup", True)): return energy, {"converged": True, "attempts": attempts}
    dm0 = mf.make_rdm1(); mf.level_shift = 0.0; mf.damp = 0.0; energy = float(mf.kernel(dm0=dm0)); record(3, energy, "required_unshifted_cleanup")
    if not bool(mf.converged): raise SCFConvergenceError("Required unshifted cleanup failed", attempts)
    return energy, {"converged": True, "attempts": attempts}

class _SCFConvergenceGatedGradientScanner:
    def __init__(self, mf: Any, retry: Mapping[str, Any]) -> None:
        self._energy_scanner = mf.as_scanner(); self._retry = dict(retry); self.base = self._energy_scanner; self.atmlst = None; self.evaluations = []
    @property
    def mol(self): return self._energy_scanner.mol
    @property
    def verbose(self): return int(getattr(self._energy_scanner, "verbose", 0) or 0)
    @property
    def converged(self): return bool(getattr(self._energy_scanner, "converged", False))
    def __getattr__(self, name): return getattr(self._energy_scanner, name)
    def __call__(self, mol):
        evaluation = len(self.evaluations) + 1
        try: energy, summary = run_scf_with_retry(self._energy_scanner, self._retry, mol=mol)
        except SCFConvergenceError as exc:
            self.evaluations.append({"evaluation": evaluation, "scf_converged": False, "gradient_evaluated": False, "attempts": exc.attempts})
            raise SCFConvergenceError(f"Geometry-point SCF failed at evaluation {evaluation}; no gradient evaluated", exc.attempts, context={"geometry_evaluation": evaluation, "gradient_evaluated": False}) from exc
        if not self.converged: raise SCFConvergenceError("Geometry SCF is unconverged", summary["attempts"], context={"geometry_evaluation": evaluation, "gradient_evaluated": False})
        gradient_method = self._energy_scanner.nuc_grad_method()
        if self.atmlst is not None: gradient_method.atmlst = self.atmlst
        gradient = to_cpu_array(gradient_method.kernel()); self.evaluations.append({"evaluation": evaluation, "scf_converged": True, "gradient_evaluated": True, "attempts": summary["attempts"]}); return float(energy), gradient
    def summary(self):
        return {"enabled": True, "geometry_evaluations": len(self.evaluations), "scf_retry_attempts": sum(max(0, len(x.get("attempts", []))-1) for x in self.evaluations), "all_returned_gradients_scf_converged": bool(self.evaluations) and all(x["scf_converged"] and x["gradient_evaluated"] for x in self.evaluations), "evaluations": self.evaluations}
class _GradientMethod:
    def __init__(self, scanner): self._scanner = scanner
    def as_scanner(self): return self._scanner
class _GatedMethod:
    def __init__(self, mf, scanner): self._mf, self._scanner = mf, scanner
    @property
    def mol(self): return self._mf.mol
    def nuc_grad_method(self): return _GradientMethod(self._scanner)
    def __getattr__(self, name): return getattr(self._mf, name)

def trajectory_callback(path: str | Path, tag: str, *, preserve_existing: bool = False, checkpoint_xyz_path: str | Path | None = None, checkpoint_json_path: str | Path | None = None, checkpoint_metadata: Mapping[str, Any] | None = None):
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_xyz = None if checkpoint_xyz_path is None else Path(checkpoint_xyz_path)
    checkpoint_json = None if checkpoint_json_path is None else Path(checkpoint_json_path)
    if not preserve_existing:
        for stale in (target, checkpoint_xyz, checkpoint_json):
            if stale is not None and stale.exists(): stale.unlink()
    def callback(env):
        mol = env.get("mol")
        if mol is None: return
        elements = [mol.atom_symbol(i) for i in range(mol.natm)]
        coordinates = to_cpu_array(mol.atom_coords(unit="Angstrom"))
        with target.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"{mol.natm}\n{tag} segment={env.get('geometry_segment')} cycle={getattr(env.get('self'), 'cycle', None)} energy_hartree={env.get('energy')}\n")
            for element, xyz in zip(elements, coordinates): handle.write(f"{element:<2s} {float(xyz[0]): .12f} {float(xyz[1]): .12f} {float(xyz[2]): .12f}\n")
        if checkpoint_xyz is not None and checkpoint_json is not None:
            atomic_xyz(checkpoint_xyz,elements,coordinates,comment=f"{tag}; last SCF-gated geometry")
            checkpoint_elements,checkpoint_coordinates=read_xyz(checkpoint_xyz)
            payload=dict(checkpoint_metadata or {})
            payload.update({"schema_name":"born_haber.geometry_checkpoint","schema_version":"1.0.0","status":"valid","trajectory_path":str(target.resolve()),"checkpoint_xyz_path":str(checkpoint_xyz.resolve()),"checkpoint_xyz_sha256":file_sha256(checkpoint_xyz),"geometry_sha256":geometry_sha256(checkpoint_elements,checkpoint_coordinates),"elements":checkpoint_elements,"energy_hartree":None if env.get("energy") is None else float(env["energy"]),"updated_at_geometry_segment":env.get("geometry_segment"),"updated_at_geometry_cycle":getattr(env.get("self"),"cycle",None)})
            atomic_json(checkpoint_json,payload)
    return callback
def run_geometry_optimization(mf, *, maxsteps: int, retry: Mapping[str, Any], callback=None):
    """Optimize in restartable segments while preserving the per-step SCF gate.

    Large floppy Li(EC)n clusters can exhaust geomeTRIC's default 100 steps even
    though their energy and gradients are still improving.  A non-converged
    segment is therefore continued from its final geometry with a fresh
    optimizer Hessian.  SCF failures are never converted into restarts: they
    still raise immediately from the gated scanner.
    """
    from pyscf.geomopt.geometric_solver import kernel
    segment_steps = int(maxsteps)
    max_segments = int(retry.get("geometry_continuation_segments", 3))
    if segment_steps <= 0 or max_segments <= 0:
        raise ValueError("geometry maxsteps and continuation segments must be positive")
    segments = []
    all_evaluations = []
    total_scf_retries = 0
    final_mol = mf.mol
    for segment_index in range(1, max_segments + 1):
        start_geometry_hash = geometry_sha256(
            [final_mol.atom_symbol(i) for i in range(final_mol.natm)],
            final_mol.atom_coords(unit="Angstrom"),
        )
        scanner = _SCFConvergenceGatedGradientScanner(mf, retry)
        segment_callback = callback
        if callback is not None:
            def segment_callback(env, index=segment_index):
                enriched = dict(env); enriched["geometry_segment"] = index; callback(enriched)
        converged, final_mol = kernel(
            _GatedMethod(mf, scanner),
            assert_convergence=True,
            callback=segment_callback,
            maxsteps=segment_steps,
        )
        summary = scanner.summary()
        end_geometry_hash = geometry_sha256(
            [final_mol.atom_symbol(i) for i in range(final_mol.natm)],
            final_mol.atom_coords(unit="Angstrom"),
        )
        last_attempts = summary["evaluations"][-1].get("attempts", []) if summary["evaluations"] else []
        segment_record = {
            "segment": segment_index,
            "converged": bool(converged),
            "maxsteps": segment_steps,
            "geometry_evaluations": summary["geometry_evaluations"],
            "scf_retry_attempts": summary["scf_retry_attempts"],
            "all_returned_gradients_scf_converged": summary["all_returned_gradients_scf_converged"],
            "start_geometry_sha256": start_geometry_hash,
            "end_geometry_sha256": end_geometry_hash,
            "end_energy_hartree": None if not last_attempts else last_attempts[-1].get("energy_hartree"),
            "restart_density_source": "initial_mean_field" if segment_index == 1 else "previous_segment_converged_density",
        }
        segments.append(segment_record)
        total_scf_retries += int(summary["scf_retry_attempts"])
        for evaluation in summary["evaluations"]:
            item = dict(evaluation)
            item["segment"] = segment_index
            item["segment_evaluation"] = item.pop("evaluation")
            item["evaluation"] = len(all_evaluations) + 1
            all_evaluations.append(item)
        combined = {
            "enabled": True,
            "geometry_evaluations": len(all_evaluations),
            "scf_retry_attempts": total_scf_retries,
            "all_returned_gradients_scf_converged": bool(all_evaluations) and all(
                item["scf_converged"] and item["gradient_evaluated"] for item in all_evaluations
            ),
            "evaluations": all_evaluations,
        }
        info = {
            "converged": bool(converged),
            "maxsteps": segment_steps,
            "maxsteps_per_segment": segment_steps,
            "maximum_segments": max_segments,
            "total_step_budget": max_segments * segment_steps,
            "segments_used": segment_index,
            "total_geometry_evaluations": len(all_evaluations),
            "segments": segments,
            "scf_convergence_gate": combined,
        }
        if not summary["all_returned_gradients_scf_converged"]:
            raise GeometryOptimizationError(f"Geometry SCF gradient gate failed in segment {segment_index}",info)
        if converged:
            return final_mol, info
        if segment_index < max_segments:
            # PySCF's SCF scanner owns the last converged MOs.  Reuse that
            # scanner so the next segment starts from the prior density rather
            # than switching a near-degenerate UKS root via a fresh MINAO guess.
            mf = scanner._energy_scanner
            del scanner
            reset = getattr(mf, "reset", None)
            if callable(reset):
                reset(final_mol)
            else:
                mf.mol = final_mol
            release_accelerator_memory()
    raise GeometryOptimizationError(
        f"Geometry optimization did not converge after {max_segments} segments "
        f"({max_segments * segment_steps} allowed steps); SCF converged for all "
        f"{len(all_evaluations)} evaluated gradients",
        info,
    )

def make_mol(elements, coordinates, *, charge: int, spin_2s: int, basis: str, log_path: str | Path):
    from pyscf import gto
    target = Path(log_path); target.parent.mkdir(parents=True, exist_ok=True)
    return gto.M(atom=[(e, tuple(map(float, xyz))) for e, xyz in zip(elements, coordinates)], basis=basis, charge=int(charge), spin=int(spin_2s), unit="Angstrom", verbose=4, output=str(target))
def make_mf(mol, method, *, device: str, pcm=None):
    from pyscf import dft
    if device not in {"cpu", "gpu"}: raise ValueError("device must be cpu or gpu")
    mf = dft.RKS(mol, xc=str(method["xc"])) if mol.spin == 0 else dft.UKS(mol, xc=str(method["xc"])); mf.grids.level = int(method["grid_level"]); mf.grids.atom_grid = tuple(method["atom_grid"])
    if hasattr(mf, "nlcgrids"): mf.nlcgrids.atom_grid = tuple(method["nlc_atom_grid"])
    density_fitting = bool(method["density_fitting"])
    if density_fitting: mf = mf.density_fit(auxbasis=str(method["auxbasis"]))
    if device == "gpu": mf = mf.to_gpu()
    if pcm is not None:
        mf = mf.PCM(); mf.with_solvent.method = str(pcm["method"]); mf.with_solvent.eps = float(pcm["epsilon"]); mf.with_solvent.lebedev_order = int(pcm["lebedev_order"])
    mf.conv_tol = float(method["scf_conv_tol"]); mf.direct_scf_tol = float(method["direct_scf_tol"]); mf.max_cycle = int(method["scf_max_cycle"]); mf.direct_scf = not density_fitting; return mf
def spin_square_summary(mf):
    if int(mf.mol.spin) == 0: return None
    value = mf.spin_square(); return {"s2": float(to_cpu_array(value[0]).reshape(-1)[0]), "multiplicity_estimate": float(to_cpu_array(value[1]).reshape(-1)[0])}
def _as_hessian4(value, natm: int):
    np = _numpy(); array = np.asarray(to_cpu_array(value), dtype=float)
    if array.shape == (natm, natm, 3, 3): return array
    if array.shape == (3*natm, 3*natm): return array.reshape(natm,3,natm,3).transpose(0,2,1,3)
    raise ValueError(f"Unexpected Hessian shape {array.shape}")
def thermo_value(record, key):
    value = record[key]
    if isinstance(value, (list, tuple)) and value: return float(value[0])
    if isinstance(value, Mapping) and "value" in value: return float(value["value"])
    return float(value)
def frequency_and_rrho(mf, thermochemistry, *, hessian_npz_path):
    np = _numpy()
    if not bool(mf.converged):
        raise RuntimeError("Frequency center SCF unconverged")
    gradient = np.asarray(to_cpu_array(mf.nuc_grad_method().kernel()), dtype=float)
    maximum = float(np.max(np.abs(gradient)))
    threshold = float(thermochemistry["maximum_gradient_component_hartree_per_bohr"])
    if gradient.shape != (mf.mol.natm, 3) or not np.all(np.isfinite(gradient)) or maximum > threshold:
        raise RuntimeError(f"Stationarity gradient gate failed: {maximum:.6e} > {threshold:.6e}")
    hobj = mf.Hessian()
    if hasattr(hobj, "auxbasis_response"):
        hobj.auxbasis_response = 2
    hessian = _as_hessian4(hobj.kernel(), mf.mol.natm)
    flat = hessian.transpose(0, 2, 1, 3).reshape(3 * mf.mol.natm, 3 * mf.mol.natm)
    norm = float(np.linalg.norm(flat))
    asym = float(np.linalg.norm(flat - flat.T)) / max(norm, np.finfo(float).eps)
    if not np.isfinite(asym) or asym > 1e-6:
        raise RuntimeError(f"Hessian antisymmetry too large: {asym}")
    flat = 0.5 * (flat + flat.T)
    hessian = flat.reshape(mf.mol.natm, 3, mf.mol.natm, 3).transpose(0, 2, 1, 3)
    from pyscf.hessian import thermo
    analysis = thermo.harmonic_analysis(mf.mol, hessian, imaginary_freq=False)
    scale = float(thermochemistry["frequency_scale_factor"])
    freq_au = np.asarray(analysis["freq_au"], dtype=float) * scale
    freq_cm = np.asarray(analysis["freq_wavenumber"], dtype=float) * scale
    normal_modes = np.asarray(analysis["norm_mode"], dtype=float)
    reduced_masses = np.asarray(analysis["reduced_mass"], dtype=float)
    force_constants = np.asarray(analysis["force_const_au"], dtype=float)

    # Persist the signed spectrum and modes before applying the minimum gate.
    # This makes a failed structure mode-followable without recomputing its Hessian.
    target = Path(hessian_npz_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(target) + ".tmp.npz")
    try:
        np.savez_compressed(
            temporary,
            hessian_hartree_per_bohr2=hessian,
            gradient_hartree_per_bohr=gradient,
            frequencies_au=freq_au,
            frequencies_cm1=freq_cm,
            normal_modes=normal_modes,
            reduced_masses_amu=reduced_masses,
            force_constants_au=force_constants,
        )
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()

    if not np.all(np.isfinite(freq_cm)):
        raise RuntimeError(f"Non-finite frequency analysis: {freq_cm.tolist()}")
    nonpositive = freq_cm[freq_cm <= 0]
    minimum = int(nonpositive.size) == 0
    record = {
        "center_gradient": {
            "max_abs_component_hartree_per_bohr": maximum,
            "hard_threshold_hartree_per_bohr": threshold,
        },
        "hessian": {
            "class": f"{type(hobj).__module__}.{type(hobj).__name__}",
            "auxbasis_response": getattr(hobj, "auxbasis_response", None),
            "relative_antisymmetry_before_symmetrization": asym,
            "npz_path": str(target.resolve()),
            "npz_sha256": file_sha256(target),
            "contains_normal_modes": True,
        },
        "frequencies_cm1": freq_cm.tolist(),
        "frequency_count": int(freq_cm.size),
        "imaginary_frequency_count": int(nonpositive.size),
        "nonpositive_frequencies_cm1": nonpositive.tolist(),
        "minimum_gate_passed": minimum,
        "thermochemistry_status": "valid_rrho" if minimum else "unavailable_nonminimum",
        "rrho": None,
        "rrho_g_total_hartree": None,
        "rrho_e_electronic_hartree": float(mf.e_tot),
    }
    if not minimum:
        policy = str(thermochemistry.get("imaginary_frequency_policy", ""))
        if policy == "record_nonminimum_and_continue_electronic":
            return record
        raise RuntimeError(f"Imaginary/non-positive frequency gate failed: {freq_cm.tolist()}")
    rrho = thermo.thermo(
        mf,
        freq_au,
        temperature=float(thermochemistry["temperature_K"]),
        pressure=float(thermochemistry["pressure_Pa"]),
    )
    record.update({
        "rrho": json_safe(rrho),
        "rrho_g_total_hartree": thermo_value(rrho, "G_tot"),
        "rrho_e_electronic_hartree": thermo_value(rrho, "E_elec"),
    })
    return record

def lowdin_spin_populations(mf, fragments, *, minimum_abs_spin: float, minimum_fraction: float):
    np = _numpy(); density=np.asarray(to_cpu_array(mf.make_rdm1()))
    if not bool(mf.converged) or density.ndim!=3 or density.shape[0]!=2: raise RuntimeError("Converged unrestricted density required")
    spin=np.asarray(density[0]-density[1],dtype=float); overlap=np.asarray(to_cpu_array(mf.mol.intor_symmetric("int1e_ovlp")),dtype=float); values,vectors=np.linalg.eigh(overlap)
    if float(np.min(values))<=1e-10: raise RuntimeError("Singular AO overlap")
    root=(vectors*np.sqrt(values))@vectors.T; ao=np.real(np.diag(root@spin@root)); slices=np.asarray(mf.mol.aoslice_by_atom(),dtype=int); atoms=[]
    for i in range(mf.mol.natm):
        start,stop=int(slices[i,2]),int(slices[i,3]); atoms.append({"atom_index":i,"element":mf.mol.atom_symbol(i),"lowdin_spin_population":float(np.sum(ao[start:stop]))})
    normalized=[]; seen=set()
    for position,fragment in enumerate(fragments):
        indices=[int(x) for x in fragment.get("atom_indices",[])]
        if not indices or any(i<0 or i>=mf.mol.natm for i in indices) or seen.intersection(indices): raise ValueError("Invalid fragment atom indices")
        seen.update(indices); population=sum(atoms[i]["lowdin_spin_population"] for i in indices); normalized.append({"fragment_id":str(fragment.get("fragment_id",position)),"name":str(fragment.get("name",f"fragment_{position}")),"atom_indices":indices,"lowdin_spin_population":float(population),"absolute_lowdin_spin_population":abs(float(population))})
    if seen!=set(range(mf.mol.natm)): raise ValueError("Fragments must cover all atoms")
    ranked=sorted(normalized,key=lambda x:x["absolute_lowdin_spin_population"],reverse=True); dominant=ranked[0]; fraction=dominant["absolute_lowdin_spin_population"]/max(sum(x["absolute_lowdin_spin_population"] for x in ranked),1e-15); identified=dominant["absolute_lowdin_spin_population"]>=minimum_abs_spin and fraction>=minimum_fraction; spin_sum=float(np.sum(ao))
    return {"method":"symmetric_Lowdin_S_half_Dspin_S_half","ao_spin_population_sum":spin_sum,"expected_spin_2s":int(mf.mol.spin),"sum_error":spin_sum-float(mf.mol.spin),"atoms":atoms,"fragments":normalized,"radical_fragment":{"status":"identified" if identified else "delocalized_or_ambiguous","fragment_id":dominant["fragment_id"] if identified else None,"name":dominant["name"] if identified else None,"dominant_candidate":dominant,"fraction_of_total_absolute_fragment_spin":fraction,"ranking":[x["fragment_id"] for x in ranked]}}

def _write_spin_cube(mf,path,resolution,margin):
    np=_numpy(); density=np.asarray(to_cpu_array(mf.make_rdm1())); spin=density[0]-density[1]; overlap=np.asarray(to_cpu_array(mf.mol.intor_symmetric("int1e_ovlp"))); trace=float(np.einsum("ij,ji->",spin,overlap).real)
    from pyscf import lib
    from pyscf.dft import numint
    from pyscf.tools import cubegen
    target=Path(path); cube=cubegen.Cube(mf.mol,resolution=resolution,margin=margin); coords=cube.get_coords(); values=np.empty(cube.get_ngrids())
    for start,stop in lib.prange(0,values.size,min(8000,values.size)): values[start:stop]=numint.eval_rho(mf.mol,mf.mol.eval_gto("GTOval",coords[start:stop]),spin)
    grid=values.reshape(cube.nx,cube.ny,cube.nz); cube.write(grid,str(target),comment="Spin density rho_alpha-rho_beta (e/Bohr^3)"); dx=float(cube.xs[1]-cube.xs[0]) if cube.nx>1 else 1; dy=float(cube.ys[1]-cube.ys[0]) if cube.ny>1 else 1; dz=float(cube.zs[1]-cube.zs[0]) if cube.nz>1 else 1; voxel=abs(float(np.linalg.det(cube.box)))*dx*dy*dz
    return {"path":str(target.resolve()),"sha256":file_sha256(target),"grid_shape":[int(cube.nx),int(cube.ny),int(cube.nz)],"ao_spin_trace":trace,"cube_integral_signed":float(np.sum(grid)*voxel),"expected_spin_2s":int(mf.mol.spin)}
def write_radical_analysis(mf,fragments,output_dir,settings):
    np=_numpy(); root=Path(output_dir); root.mkdir(parents=True,exist_ok=True); xyz=root/"reduced_optimized.xyz"; write_xyz(xyz,[mf.mol.atom_symbol(i) for i in range(mf.mol.natm)],mf.mol.atom_coords(unit="Angstrom"),comment="Reduced geometry used for PCM radical analysis")
    population=lowdin_spin_populations(mf,fragments,minimum_abs_spin=float(settings["minimum_dominant_fragment_abs_spin"]),minimum_fraction=float(settings["minimum_dominant_fraction_of_abs_spin"])); population_path=root/"lowdin_spin_population.json"; atomic_json(population_path,population); occ=np.asarray(to_cpu_array(mf.mo_occ)); coeff=np.asarray(to_cpu_array(mf.mo_coeff)); energies=np.asarray(to_cpu_array(mf.mo_energy)); occupied=np.flatnonzero(occ[0]>0.5); somo=int(occupied[np.argmax(energies[0,occupied])])
    from pyscf.tools import cubegen
    resolution=float(settings["cube_resolution_bohr"]); margin=float(settings["cube_margin_bohr"]); somo_path=root/"somo_alpha.cube"; cubegen.orbital(mf.mol,str(somo_path),coeff[0,:,somo],resolution=resolution,margin=margin); spin_path=root/"spin_density.cube"; spin_cube=_write_spin_cube(mf,spin_path,resolution,margin); svg=root/"fragment_spin_population.svg"; fragments_data=population["fragments"]; maximum=max(abs(x["lowdin_spin_population"]) for x in fragments_data); lines=['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="420">','<rect width="100%" height="100%" fill="white"/>','<text x="20" y="30">Löwdin fragment spin population</text>']
    for i,item in enumerate(fragments_data):
        value=float(item["lowdin_spin_population"]); y=55+40*i; color="#2563eb" if value>=0 else "#dc2626"; lines.extend([f'<text x="20" y="{y+18}">{html.escape(item["fragment_id"])}</text>',f'<rect x="140" y="{y}" width="{500*abs(value)/max(maximum,1e-12):.2f}" height="22" fill="{color}"/>',f'<text x="650" y="{y+18}">{value:+.5f}</text>'])
    lines.append('</svg>'); svg.write_text("\n".join(lines)+"\n",encoding="utf-8"); vmd=root/"view_radical.vmd"; vmd.write_text("mol new reduced_optimized.xyz type xyz waitfor all\nmol addfile spin_density.cube type cube waitfor all\nmol addfile somo_alpha.cube type cube waitfor all\nmol delrep 0 top\nmol representation CPK 1.0 0.25 24 24\nmol color Element\nmol addrep top\nmol representation Isosurface 0.002 0 0 0 1 1\nmol color ColorID 0\nmol material Transparent\nmol addrep top\nmol representation Isosurface -0.002 0 0 0 1 1\nmol color ColorID 1\nmol material Transparent\nmol addrep top\nmol representation Isosurface 0.03 1 0 0 1 1\nmol color ColorID 4\nmol material Transparent\nmol addrep top\nmol representation Isosurface -0.03 1 0 0 1 1\nmol color ColorID 3\nmol material Transparent\nmol addrep top\ndisplay projection Orthographic\naxes location Off\n",encoding="utf-8")
    return {"lowdin_spin_population":{"path":str(population_path.resolve()),"sha256":file_sha256(population_path),**population},"somo":{"definition":"highest-energy occupied alpha UKS orbital","alpha_orbital_index_zero_based":somo,"energy_hartree":float(energies[0,somo]),"path":str(somo_path.resolve()),"sha256":file_sha256(somo_path)},"spin_density_cube":spin_cube,"visualization":{"geometry_xyz":str(xyz.resolve()),"geometry_xyz_sha256":file_sha256(xyz),"fragment_population_svg":str(svg.resolve()),"fragment_population_svg_sha256":file_sha256(svg),"vmd_script":str(vmd.resolve()),"vmd_script_sha256":file_sha256(vmd)}}
