"""Executable Li+(EC)n Born-Haber conformer workflow."""
from __future__ import annotations
import json, math, time, traceback
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence
from .backend import GeometryOptimizationError, HARTREE_TO_EV, SCFConvergenceError, atomic_json, atomic_xyz, canonical_sha256, file_sha256, frequency_and_rrho, geometry_sha256, make_mf, make_mol, read_last_xyz_frame, read_xyz, release_accelerator_memory, run_geometry_optimization, run_scf_with_retry, software_versions, spin_square_summary, strict_json, trajectory_callback, write_radical_analysis, write_xyz

def validate_liec_profile(raw: Mapping[str, Any]) -> dict[str, Any]:
    profile=json.loads(json.dumps(dict(raw)))
    if profile.get("schema_name")!="born_haber.liec_profile" or not isinstance(profile.get("schema_version"),str): raise ValueError("invalid LiEC profile schema")
    if profile.get("states")!={"oxidized":{"charge":1,"spin_2s":0},"reduced":{"charge":0,"spin_2s":1}}: raise ValueError("Li+(EC)n states must be +1/singlet -> 0/doublet")
    methods=profile.get("methods"); required={"xc","basis","grid_level","atom_grid","nlc_atom_grid","scf_conv_tol","direct_scf_tol","scf_max_cycle","density_fitting","auxbasis"}
    if not isinstance(methods,dict) or set(methods)!={"geometry","frequency","energy"}: raise ValueError("three method levels required")
    for name,method in methods.items():
        if not isinstance(method,dict) or not required.issubset(method) or str(method["xc"]).lower()!="wb97x-d3bj" or float(method["scf_conv_tol"])<=0: raise ValueError(f"invalid methods.{name}")
    if str(methods["geometry"]["basis"]).lower()!="def2-svpd" or str(methods["frequency"]["basis"]).lower()!="def2-svpd" or str(methods["energy"]["basis"]).lower()!="def2-tzvpd": raise ValueError("basis contract is SVPD geometry/frequency and TZVPD energy")
    if int(methods["geometry"].get("max_geometry_steps",0))<=0: raise ValueError("max_geometry_steps must be positive")
    retry=profile.get("scf_retry")
    if not isinstance(retry,dict) or retry.get("gate_every_geometry_gradient") is not True or retry.get("require_unshifted_cleanup") is not True: raise ValueError("SCF gate and unshifted cleanup are mandatory")
    retry.setdefault("geometry_continuation_segments",3)
    if int(retry["geometry_continuation_segments"])<=0: raise ValueError("geometry_continuation_segments must be positive")
    solution=profile.get("solution",{})
    if str(solution.get("model","")).lower()!="pcm" or str(solution.get("method","")).upper()!="IEF-PCM" or float(solution.get("epsilon",0))!=33.6: raise ValueError("solution must be IEF-PCM epsilon=33.6")
    if float(profile.get("reference_electrode",{}).get("absolute_potential_V",0))!=1.4: raise ValueError("Li/Li+ absolute reference potential must be +1.4 V")
    thermo=profile.get("thermochemistry",{})
    for field in ("temperature_K","pressure_Pa","frequency_scale_factor","maximum_gradient_component_hartree_per_bohr"):
        if not math.isfinite(float(thermo.get(field,0))) or float(thermo.get(field,0))<=0: raise ValueError(f"invalid thermochemistry.{field}")
    if thermo.get("primary_model")!="rrho" or float(thermo.get("reaction_standard_state_correction_eV",math.nan))!=0: raise ValueError("RRHO and zero one-cluster standard-state correction required")
    policies={"fail_on_any_nonpositive_projected_mode","record_nonminimum_and_continue_electronic"}
    if thermo.get("imaginary_frequency_policy") not in policies: raise ValueError("unsupported imaginary-frequency policy")
    if thermo.get("imaginary_frequency_policy")=="record_nonminimum_and_continue_electronic" and thermo.get("allow_electronic_cycle_when_rrho_invalid") is not True: raise ValueError("electronic continuation must be explicit")
    analysis=profile.get("radical_analysis",{})
    if any(float(analysis.get(x,0))<=0 for x in ("cube_resolution_bohr","minimum_dominant_fragment_abs_spin","minimum_dominant_fraction_of_abs_spin")) or float(analysis.get("cube_margin_bohr",-1))<0: raise ValueError("invalid radical analysis settings")
    return profile
def load_liec_profile(path): return validate_liec_profile(strict_json(path))
def _method_signature(profile):
    payload={key:json.loads(json.dumps(profile[key])) for key in ("methods","scf_retry","solution","thermochemistry","reference_electrode","radical_analysis")}
    # Continuation changes only what happens after an otherwise failed
    # max-step segment.  Excluding it preserves compatibility with completed
    # <=100-step conformers; the effective policy is still signed separately
    # in every geometry checkpoint and recorded in optimization metadata.
    payload["scf_retry"].pop("geometry_continuation_segments",None)
    return canonical_sha256(payload)
def _resolve_xyz(metadata_path,metadata):
    raw=metadata.get("xyz_path")
    if not isinstance(raw,str): raise ValueError("metadata xyz_path missing")
    path=Path(raw).expanduser(); path=(metadata_path.parent/path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_file(): raise FileNotFoundError(path)
    return path
def _validate_input(metadata,elements):
    formula=Counter(elements); values={formula["C"]//3,formula["H"]//4,formula["O"]//3}
    if formula["Li"]!=1 or len(values)!=1: raise ValueError(f"not pure Li+(EC)n: {formula}")
    n=next(iter(values)); fragments=metadata.get("fragments")
    if n not in {1,2,3,4} or formula!=Counter({"Li":1,"C":3*n,"H":4*n,"O":3*n}) or not isinstance(fragments,list) or len(fragments)!=n+1: raise ValueError("invalid formula/n/fragments")
    indices=[int(i) for fragment in fragments for i in fragment.get("atom_indices",[])]
    if sorted(indices)!=list(range(len(elements))): raise ValueError("fragments must cover atoms exactly once")
    return n
def _artifacts(paths):
    records=[]
    for raw in paths:
        path=Path(raw)
        if not path.is_file(): raise FileNotFoundError(path)
        records.append({"path":str(path.resolve()),"sha256":file_sha256(path),"size_bytes":path.stat().st_size})
    return records
def _cache(path,signature):
    if not path.is_file(): return None
    try: result=strict_json(path)
    except Exception: return None
    if result.get("status")!="success" or result.get("input_signature")!=signature: return None
    for item in result.get("artifacts",[]):
        artifact=Path(str(item.get("path","")))
        if not artifact.is_file() or file_sha256(artifact)!=item.get("sha256"): return None
    return result if result.get("artifacts") else None
def _failure(stage,signature,started,exc):
    error={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()}
    if isinstance(exc,SCFConvergenceError): error.update({"scf_attempts":exc.attempts,"scf_context":exc.context})
    if isinstance(exc,GeometryOptimizationError): error["geometry_optimization"]=exc.optimization_info
    return {"schema_name":"born_haber.failure","schema_version":"1.0.0","stage":stage,"status":"failed","input_signature":signature,"wall_time_sec":time.time()-started,"error":error}
def _single_point(elements,coordinates,state,method,retry,*,device,log_path,pcm):
    mol=make_mol(elements,coordinates,charge=state["charge"],spin_2s=state["spin_2s"],basis=method["basis"],log_path=log_path); mf=make_mf(mol,method,device=device,pcm=pcm); energy,summary=run_scf_with_retry(mf,retry)
    if not summary["converged"] or not bool(mf.converged): raise RuntimeError("single-point SCF escaped convergence gate")
    return mf,energy,summary

def _geometry_checkpoint_signature(*,state_name,state,elements,seed_sha256,geometry_method,retry,device):
    return canonical_sha256({"state_name":state_name,"state":state,"elements":list(elements),"seed_sha256":seed_sha256,"geometry_method":geometry_method,"scf_retry":retry,"device":device})
def _load_geometry_checkpoint(metadata_path,xyz_path,expected_signature,elements):
    if not metadata_path.is_file() or not xyz_path.is_file(): return None
    try:
        metadata=strict_json(metadata_path)
        if metadata.get("status")!="valid" or metadata.get("checkpoint_signature")!=expected_signature: return None
        if metadata.get("checkpoint_xyz_sha256")!=file_sha256(xyz_path): return None
        checkpoint_elements,coordinates=read_xyz(xyz_path)
        if list(checkpoint_elements)!=list(elements): return None
        if metadata.get("geometry_sha256")!=geometry_sha256(elements,coordinates): return None
        return metadata,coordinates
    except Exception:
        return None
def _legacy_geometry_failure(previous,state_name,allowed_signatures):
    if not isinstance(previous,dict) or previous.get("status")!="failed": return False
    if previous.get("input_signature") not in set(allowed_signatures): return False
    stage=str(previous.get("stage",""))
    if stage==f"state:{state_name}:geometry_optimization": return True
    trace=str(previous.get("error",{}).get("traceback",""))
    return stage==f"state:{state_name}" and "run_geometry_optimization" in trace

def run_state(*,state_name,state,elements,seed_coordinates,fragments,seed_sha256,profile,output_dir,device,force):
    root=Path(output_dir)/state_name; root.mkdir(parents=True,exist_ok=True); result_path=root/"state_result.json"; signature=canonical_sha256({"state_name":state_name,"state":state,"seed_sha256":seed_sha256,"fragments":fragments,"profile":_method_signature(profile),"device":device})
    legacy_signature=canonical_sha256({"state_name":state_name,"state":state,"seed_sha256":seed_sha256,"profile":_method_signature(profile),"device":device})
    if not force:
        cached=_cache(result_path,signature)
        if cached is not None: return cached
    started=time.time()
    phase="initialization";resume={"used":False,"source":"original_input"};checkpoint_context=None
    try:
        geometry=profile["methods"]["geometry"]
        frequency_method=profile["methods"]["frequency"]
        energy_method=profile["methods"]["energy"]
        retry=profile["scf_retry"]
        trajectory=root/"gas_opt_trajectory.xyz"
        checkpoint_xyz=root/"gas_opt_checkpoint.xyz"
        checkpoint_json=root/"gas_opt_checkpoint.json"
        checkpoint_signature=_geometry_checkpoint_signature(state_name=state_name,state=state,elements=elements,seed_sha256=seed_sha256,geometry_method=geometry,retry=retry,device=device)
        checkpoint_context={"signature":checkpoint_signature,"xyz_path":str(checkpoint_xyz.resolve()),"metadata_path":str(checkpoint_json.resolve())}
        optimization_seed=seed_coordinates
        if not force:
            checkpoint=_load_geometry_checkpoint(checkpoint_json,checkpoint_xyz,checkpoint_signature,elements)
            if checkpoint is not None:
                checkpoint_metadata,resumed_coordinates=checkpoint
                optimization_seed=resumed_coordinates
                resume={"used":True,"source":"geometry_checkpoint","path":str(checkpoint_xyz.resolve()),"geometry_sha256":checkpoint_metadata["geometry_sha256"],"checkpoint_signature":checkpoint_signature}
            elif trajectory.is_file() and result_path.is_file():
                try: previous=strict_json(result_path)
                except Exception: previous=None
                if _legacy_geometry_failure(previous,state_name,(signature,legacy_signature)):
                    resumed_elements,resumed_coordinates=read_last_xyz_frame(trajectory)
                    if list(resumed_elements)!=list(elements): raise RuntimeError("Trajectory resume element order mismatch")
                    optimization_seed=resumed_coordinates
                    atomic_xyz(checkpoint_xyz,elements,resumed_coordinates,comment=f"{state_name}; imported legacy SCF-gated geometry")
                    checkpoint_elements,checkpoint_coordinates=read_xyz(checkpoint_xyz)
                    checkpoint_geometry_hash=geometry_sha256(checkpoint_elements,checkpoint_coordinates)
                    atomic_json(checkpoint_json,{"schema_name":"born_haber.geometry_checkpoint","schema_version":"1.0.0","status":"valid","checkpoint_signature":checkpoint_signature,"state_name":state_name,"seed_sha256":seed_sha256,"device":device,"checkpoint_xyz_path":str(checkpoint_xyz.resolve()),"checkpoint_xyz_sha256":file_sha256(checkpoint_xyz),"geometry_sha256":checkpoint_geometry_hash,"elements":list(elements),"source":"legacy_trajectory","trajectory_path":str(trajectory.resolve())})
                    resume={"used":True,"source":"legacy_trajectory","path":str(checkpoint_xyz.resolve()),"trajectory_path":str(trajectory.resolve()),"geometry_sha256":checkpoint_geometry_hash,"checkpoint_signature":checkpoint_signature}
        phase="geometry_setup"
        mol=make_mol(elements,optimization_seed,charge=state["charge"],spin_2s=state["spin_2s"],basis=geometry["basis"],log_path=root/"gas_opt.log")
        mf=make_mf(mol,geometry,device=device,pcm=None)
        checkpoint_metadata={"checkpoint_signature":checkpoint_signature,"state_name":state_name,"seed_sha256":seed_sha256,"device":device}
        callback=trajectory_callback(trajectory,state_name,preserve_existing=bool(resume["used"]),checkpoint_xyz_path=checkpoint_xyz,checkpoint_json_path=checkpoint_json,checkpoint_metadata=checkpoint_metadata)
        phase="geometry_optimization"
        optimized,opt_info=run_geometry_optimization(mf,maxsteps=geometry["max_geometry_steps"],retry=retry,callback=callback)
        opt_info["resume"]=resume
        coordinates=optimized.atom_coords(unit="Angstrom")
        optimized_path=root/"gas_optimized.xyz"
        write_xyz(optimized_path,elements,coordinates,comment=f"{state_name}; gas optimized SVPD")
        geometry_hash=geometry_sha256(elements,coordinates)
        del mf,mol
        release_accelerator_memory()

        phase="frequency_and_thermochemistry"
        freq_mf,low_energy,freq_scf=_single_point(elements,coordinates,state,frequency_method,retry,device=device,log_path=root/"gas_frequency.log",pcm=None)
        frequency=frequency_and_rrho(freq_mf,profile["thermochemistry"],hessian_npz_path=root/"gas_frequency_data.npz")
        del freq_mf
        release_accelerator_memory()
        if abs(frequency["rrho_e_electronic_hartree"]-low_energy)>1e-6: raise RuntimeError("frequency-center E_elec mismatch")

        phase="high_level_gas_single_point"
        gas_mf,gas_energy,gas_scf=_single_point(elements,coordinates,state,energy_method,retry,device=device,log_path=root/"gas_tzvpd_sp.log",pcm=None)
        del gas_mf
        release_accelerator_memory()
        phase="high_level_pcm_single_point"
        pcm_mf,pcm_energy,pcm_scf=_single_point(elements,coordinates,state,energy_method,retry,device=device,log_path=root/"pcm_tzvpd_sp.log",pcm=profile["solution"])

        rrho_total=frequency["rrho_g_total_hartree"]
        thermal=None if rrho_total is None else rrho_total-low_energy
        solvation=pcm_energy-gas_energy
        electronic=gas_energy+solvation
        rrho=None if thermal is None else electronic+thermal
        artifact_paths=[optimized_path,trajectory,checkpoint_xyz,checkpoint_json,frequency["hessian"]["npz_path"]]
        radical=None
        if state_name=="reduced":
            phase="radical_analysis"
            radical=write_radical_analysis(pcm_mf,fragments,root/"radical_analysis",profile["radical_analysis"])
            artifact_paths.extend([radical["lowdin_spin_population"]["path"],radical["somo"]["path"],radical["spin_density_cube"]["path"],radical["visualization"]["fragment_population_svg"],radical["visualization"]["vmd_script"]])
        spin_square=spin_square_summary(pcm_mf)
        del pcm_mf
        release_accelerator_memory()
        minimum=bool(frequency["minimum_gate_passed"])
        result={"schema_name":"born_haber.state_result","schema_version":"1.1.0","status":"success","state_name":state_name,"state":dict(state),"input_signature":signature,"optimized_geometry":{"path":str(optimized_path.resolve()),"sha256":file_sha256(optimized_path),"geometry_sha256":geometry_hash,"elements":list(elements),"coordinates_angstrom":coordinates},"optimization":opt_info,"method_contract":{"geometry":geometry,"frequency":frequency_method,"energy":energy_method,"solution":profile["solution"],"gas_and_pcm_sp_geometry_sha256":geometry_hash,"same_geometry_gas_pcm":True},"scf":{"frequency_center":freq_scf,"high_level_gas":gas_scf,"high_level_pcm":pcm_scf,"all_converged":True},"frequency_and_thermochemistry":frequency,"energies":{"low_level_gas_electronic_hartree":low_energy,"low_level_rrho_g_total_hartree":rrho_total,"thermal_correction_g_minus_e_hartree":thermal,"high_level_gas_electronic_hartree":gas_energy,"high_level_pcm_electronic_hartree":pcm_energy,"solvation_delta_e_hartree":solvation,"born_haber_electronic_composite_hartree":electronic,"born_haber_rrho_composite_hartree":rrho,"born_haber_electronic_composite_eV":electronic*HARTREE_TO_EV,"born_haber_rrho_composite_eV":None if rrho is None else rrho*HARTREE_TO_EV,"assembly_equation_electronic":"E_high_PCM at the gas-optimized geometry","assembly_equation_rrho":"E_high_PCM + (G_low_RRHO-E_low_gas), only when the minimum gate passes"},"spin_square":spin_square,"radical_analysis":radical,"quality":{"optimization_converged":True,"every_geometry_gradient_scf_gated":True,"all_terminal_scfs_converged":True,"electronic_cycle_complete":True,"stationary_point_is_minimum":minimum,"rrho_thermochemistry_valid":minimum,"imaginary_frequency_count":int(frequency["imaginary_frequency_count"]),"same_geometry_high_level_gas_pcm":True},"software_versions":software_versions(),"wall_time_sec":time.time()-started}
        result["artifacts"]=_artifacts(artifact_paths)
        atomic_json(result_path,result)
        return strict_json(result_path)
    except BaseException as exc:
        failure=_failure(f"state:{state_name}:{phase}",signature,started,exc)
        failure["resume"]=resume
        if checkpoint_context is not None: failure["geometry_checkpoint"]=checkpoint_context
        atomic_json(result_path,failure); raise

def run_conformer(metadata_json,profile_json,output_dir,*,device="gpu",force=False):
    started=time.time(); metadata_path=Path(metadata_json).expanduser().resolve(); profile_path=Path(profile_json).expanduser().resolve(); root=Path(output_dir).expanduser().resolve(); root.mkdir(parents=True,exist_ok=True); result_path=root/"conformer_result.json"; metadata=strict_json(metadata_path); profile=load_liec_profile(profile_path); xyz_path=_resolve_xyz(metadata_path,metadata); elements,coordinates=read_xyz(xyz_path); n=_validate_input(metadata,elements); seed_sha=file_sha256(xyz_path); signature=canonical_sha256({"metadata":file_sha256(metadata_path),"xyz":seed_sha,"profile":file_sha256(profile_path),"device":device})
    if not force:
        cached=_cache(result_path,signature)
        if cached is not None:return cached
    try:
        states={name:run_state(state_name=name,state=profile["states"][name],elements=elements,seed_coordinates=coordinates,fragments=metadata["fragments"],seed_sha256=seed_sha,profile=profile,output_dir=root,device=device,force=force) for name in ("oxidized","reduced")}
        quality={"all_states_success":all(x["status"]=="success" for x in states.values()),"all_scfs_converged":all(x["scf"]["all_converged"] for x in states.values()),"all_geometry_gradients_scf_gated":all(x["quality"]["every_geometry_gradient_scf_gated"] for x in states.values()),"electronic_cycle_complete":all(x["quality"]["electronic_cycle_complete"] for x in states.values()),"all_stationary_points_are_minima":all(x["quality"]["stationary_point_is_minimum"] for x in states.values()),"all_rrho_thermochemistry_valid":all(x["quality"]["rrho_thermochemistry_valid"] for x in states.values()),"reduced_radical_analysis_complete":states["reduced"]["radical_analysis"] is not None}
        required=("all_states_success","all_scfs_converged","all_geometry_gradients_scf_gated","electronic_cycle_complete","reduced_radical_analysis_complete")
        if not all(quality[key] for key in required):raise RuntimeError(f"electronic quality gates failed: {quality}")
        result={"schema_name":"born_haber.conformer_result","schema_version":"1.1.0","status":"success","tag":metadata["tag"],"n":n,"conformer_index":int(metadata.get("structure_provenance",{}).get("conformer_index",0)),"input_signature":signature,"inputs":{"metadata_json":str(metadata_path),"metadata_sha256":file_sha256(metadata_path),"seed_xyz":str(xyz_path),"seed_xyz_sha256":seed_sha,"profile_json":str(profile_path),"profile_sha256":file_sha256(profile_path)},"profile_signature":_method_signature(profile),"states":states,"quality":quality,"wall_time_sec":time.time()-started}
        conformer_artifacts=[root/"oxidized"/"state_result.json",root/"reduced"/"state_result.json"]
        conformer_artifacts.extend(item["path"] for state_result in states.values() for item in state_result["artifacts"])
        result["artifacts"]=_artifacts(conformer_artifacts); atomic_json(result_path,result); return strict_json(result_path)
    except BaseException as exc: atomic_json(result_path,_failure("conformer",signature,started,exc)); raise
