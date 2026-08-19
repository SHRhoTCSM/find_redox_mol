"""Ensemble Li+(EC)n conformers and compare the published C-PCM references."""
from __future__ import annotations
import csv, math
from pathlib import Path
from typing import Any, Mapping, Sequence
from .backend import atomic_json, file_sha256, read_xyz, strict_json
from .energy import absolute_reference_reduction_potential_V, conformer_ensemble_free_energy_eV, reduction_delta_g_eV
from .workflow import _method_signature, load_liec_profile

def _pair_distance_fingerprint(elements: Sequence[str], coordinates: Sequence[Sequence[float]]) -> list[float]:
    records=[]
    for i in range(len(elements)):
        for j in range(i+1,len(elements)):
            records.append(("-".join(sorted((elements[i],elements[j]))),math.sqrt(sum((float(coordinates[i][k])-float(coordinates[j][k]))**2 for k in range(3)))))
    records.sort(); return [value for _,value in records]
def _fingerprint_rms(left,right):
    return math.inf if len(left)!=len(right) or not left else math.sqrt(sum((a-b)**2 for a,b in zip(left,right))/len(left))
def _geometry(result,state):
    geometry=result["states"][state]["optimized_geometry"]; elements=list(geometry.get("elements") or []); coordinates=geometry.get("coordinates_angstrom")
    return (elements,coordinates) if elements and isinstance(coordinates,list) else read_xyz(geometry["path"])
def _deduplicate(conformers,state,profile,energy_key="born_haber_electronic_composite_eV"):
    settings=profile["conformers"]; distance=float(settings["dedup_distance_fingerprint_rms_angstrom"]); energy_tolerance=float(settings["dedup_energy_tolerance_eV"]); ordered=sorted(conformers,key=lambda x:float(x["states"][state]["energies"][energy_key])); retained=[]; excluded=[]
    for candidate in ordered:
        elements,coordinates=_geometry(candidate,state); fingerprint=_pair_distance_fingerprint(elements,coordinates); energy=float(candidate["states"][state]["energies"][energy_key]); duplicate=None
        for previous,previous_fingerprint in retained:
            delta=abs(energy-float(previous["states"][state]["energies"][energy_key])); rms=_fingerprint_rms(fingerprint,previous_fingerprint)
            if rms<=distance and delta<=energy_tolerance: duplicate=(previous,rms,delta); break
        if duplicate is None: retained.append((candidate,fingerprint))
        else: excluded.append({"tag":candidate["tag"],"reason":"duplicate_optimized_geometry_and_energy","duplicate_of":duplicate[0]["tag"],"distance_fingerprint_rms_angstrom":duplicate[1],"delta_energy_eV":duplicate[2],"energy_key":energy_key})
    return [x for x,_ in retained],excluded
def _references(path):
    result={}
    with Path(path).open("r",encoding="utf-8-sig",newline="") as handle:
        for row in csv.DictReader(handle): row["reference_potential_V_vs_Li"]=float(row["reference_potential_V_vs_Li"]); result[int(row["n"])]=row
    if set(result)!={1,2,3,4}:raise ValueError("reference CSV must have n=1..4")
    return result
def _validate(result,expected):
    if result.get("status")!="success" or result.get("tag")!=expected["tag"] or int(result.get("n",0))!=int(expected["n"]):raise RuntimeError(f"failed/mismatched result {expected['tag']}")
    required_result=("all_states_success","all_scfs_converged","all_geometry_gradients_scf_gated","electronic_cycle_complete","reduced_radical_analysis_complete")
    if not all(bool(result["quality"].get(key)) for key in required_result):raise RuntimeError(f"electronic quality failure {expected['tag']}")
    for state in ("oxidized","reduced"):
        quality=result["states"][state]["quality"]
        required=("optimization_converged","every_geometry_gradient_scf_gated","all_terminal_scfs_converged","electronic_cycle_complete","same_geometry_high_level_gas_pcm")
        electronic=result["states"][state]["energies"].get("born_haber_electronic_composite_eV")
        if not all(bool(quality.get(key)) for key in required) or electronic is None or not math.isfinite(float(electronic)):raise RuntimeError(f"state electronic quality failure {expected['tag']} {state}")
    radical=result["states"]["reduced"].get("radical_analysis")
    for section in ("lowdin_spin_population","somo","spin_density_cube"):
        artifact=radical[section] if radical else {}; path=Path(str(artifact.get("path","")))
        if not path.is_file() or file_sha256(path)!=artifact.get("sha256"):raise RuntimeError(f"radical artifact failure {path}")

FIELDS=["n","input_conformer_count","oxidized_unique_conformer_count","reduced_unique_conformer_count","delta_g_electronic_eV","potential_electronic_V_vs_Li","delta_g_rrho_eV","potential_rrho_V_vs_Li","reference_potential_V_vs_Li","electronic_minus_reference_V","rrho_minus_reference_V"]
def _write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=FIELDS);writer.writeheader()
        for row in rows:writer.writerow({key:row[key] for key in FIELDS})
def _write_svg(path,rows):
    width,height=860,520;left,right,top,bottom=80,30,50,70;series=[("potential_electronic_V_vs_Li","#2563eb","Born-Haber electronic"),("reference_potential_V_vs_Li","#dc2626","C-PCM reference")]
    if all(row.get("potential_rrho_V_vs_Li") is not None for row in rows):series.insert(1,("potential_rrho_V_vs_Li","#16a34a","Born-Haber RRHO"))
    values=[float(row[key]) for row in rows for key,_,_ in series];minimum=math.floor((min(values)-.2)*2)/2;maximum=math.ceil((max(values)+.2)*2)/2
    if maximum<=minimum:maximum=minimum+1
    x=lambda n:left+(n-1)*(width-left-right)/3;y=lambda value:top+(maximum-value)*(height-top-bottom)/(maximum-minimum);lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">','<rect width="100%" height="100%" fill="white"/>','<text x="80" y="28">Li+(EC)n reduction potential comparison</text>']
    for tick in range(6):
        value=minimum+tick*(maximum-minimum)/5;ypos=y(value);lines.extend([f'<line x1="{left}" y1="{ypos:.2f}" x2="{width-right}" y2="{ypos:.2f}" stroke="#ddd"/>',f'<text x="8" y="{ypos+5:.2f}">{value:.2f} V</text>'])
    for n in range(1,5):lines.append(f'<text x="{x(n)-12:.2f}" y="{height-35}">n={n}</text>')
    for index,(key,color,label) in enumerate(series):
        points=" ".join(f"{x(int(row['n'])):.2f},{y(float(row[key])):.2f}" for row in rows);lines.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for row in rows:lines.append(f'<circle cx="{x(int(row["n"])):.2f}" cy="{y(float(row[key])):.2f}" r="5" fill="{color}"/>')
        lines.append(f'<text x="620" y="{60+22*index}" fill="{color}">{label}</text>')
    lines.append('</svg>');path.write_text("\n".join(lines)+"\n",encoding="utf-8")

def collect_liec_results(project_root,profile_json,reference_csv,*,strict_reference_tolerance_V=None):
    root=Path(project_root).expanduser().resolve();manifest=strict_json(root/"prepared_inputs"/"manifest.json");profile=load_liec_profile(profile_json);references=_references(reference_csv);jobs=manifest.get("jobs")
    if not isinstance(jobs,list) or len(jobs)!=12:raise RuntimeError("manifest must contain 12 jobs")
    by_n={n:[] for n in range(1,5)}
    for expected in jobs:
        n,index=int(expected["n"]),int(expected["conformer_index"]);path=root/f"n{n}"/f"conformer_{index:02d}"/"conformer_result.json"
        if not path.is_file():raise RuntimeError(f"missing {path}")
        result=strict_json(path);_validate(result,expected);by_n[n].append(result)
    if any(len(by_n[n])!=3 for n in by_n):raise RuntimeError("each n requires 3 conformers")
    signatures={x["profile_signature"] for values in by_n.values() for x in values}
    if signatures!={_method_signature(profile)}:raise RuntimeError("result profile does not match the requested profile")
    rows=[];ensembles={};radicals=[];absolute=float(profile["reference_electrode"]["absolute_potential_V"])
    for n in range(1,5):
        oxidized,excluded_ox=_deduplicate(by_n[n],"oxidized",profile)
        reduced,excluded_red=_deduplicate(by_n[n],"reduced",profile)
        temperature=float(profile["thermochemistry"]["temperature_K"])
        electronic_ox=conformer_ensemble_free_energy_eV([float(x["states"]["oxidized"]["energies"]["born_haber_electronic_composite_eV"]) for x in oxidized],[1.0]*len(oxidized),temperature)
        electronic_red=conformer_ensemble_free_energy_eV([float(x["states"]["reduced"]["energies"]["born_haber_electronic_composite_eV"]) for x in reduced],[1.0]*len(reduced),temperature)
        electronic_delta=reduction_delta_g_eV(electronic_red,electronic_ox)
        electronic={"oxidized_ensemble_g_eV":electronic_ox,"reduced_ensemble_g_eV":electronic_red,"delta_g_reduction_eV":electronic_delta,"potential_V_vs_Li":absolute_reference_reduction_potential_V(electronic_delta,1,absolute)}
        rrho_valid=all(x["states"]["oxidized"]["energies"].get("born_haber_rrho_composite_eV") is not None for x in oxidized) and all(x["states"]["reduced"]["energies"].get("born_haber_rrho_composite_eV") is not None for x in reduced)
        rrho=None
        if rrho_valid:
            rrho_ox=conformer_ensemble_free_energy_eV([float(x["states"]["oxidized"]["energies"]["born_haber_rrho_composite_eV"]) for x in oxidized],[1.0]*len(oxidized),temperature)
            rrho_red=conformer_ensemble_free_energy_eV([float(x["states"]["reduced"]["energies"]["born_haber_rrho_composite_eV"]) for x in reduced],[1.0]*len(reduced),temperature)
            rrho_delta=reduction_delta_g_eV(rrho_red,rrho_ox)
            rrho={"oxidized_ensemble_g_eV":rrho_ox,"reduced_ensemble_g_eV":rrho_red,"delta_g_reduction_eV":rrho_delta,"potential_V_vs_Li":absolute_reference_reduction_potential_V(rrho_delta,1,absolute)}
        models={"electronic":electronic,"rrho":rrho}
        reference=references[n]
        row={"n":n,"input_conformer_count":3,"oxidized_unique_conformer_count":len(oxidized),"reduced_unique_conformer_count":len(reduced),"delta_g_electronic_eV":electronic["delta_g_reduction_eV"],"potential_electronic_V_vs_Li":electronic["potential_V_vs_Li"],"delta_g_rrho_eV":None if rrho is None else rrho["delta_g_reduction_eV"],"potential_rrho_V_vs_Li":None if rrho is None else rrho["potential_V_vs_Li"],"reference_potential_V_vs_Li":reference["reference_potential_V_vs_Li"],"electronic_minus_reference_V":electronic["potential_V_vs_Li"]-reference["reference_potential_V_vs_Li"],"rrho_minus_reference_V":None if rrho is None else rrho["potential_V_vs_Li"]-reference["reference_potential_V_vs_Li"]}
        rows.append(row);ensembles[str(n)]={"models":models,"rrho_status":"valid" if rrho_valid else "unavailable_nonminimum","excluded_oxidized":excluded_ox,"excluded_reduced":excluded_red,"reference":reference}
        for result in by_n[n]:
            radical=result["states"]["reduced"]["radical_analysis"];radicals.append({"n":n,"tag":result["tag"],"radical_fragment":radical["lowdin_spin_population"]["radical_fragment"],"lowdin_spin_population_path":radical["lowdin_spin_population"]["path"],"somo_cube_path":radical["somo"]["path"],"spin_density_cube_path":radical["spin_density_cube"]["path"]})
    output=root/"summary";output.mkdir(parents=True,exist_ok=True);csv_path=output/"liec_n_potentials.csv";svg_path=output/"liec_n_reference_comparison.svg";_write_csv(csv_path,rows);_write_svg(svg_path,rows);failures=[]
    if strict_reference_tolerance_V is not None:
        if strict_reference_tolerance_V<=0:raise ValueError("strict tolerance must be positive")
        failures=[{"n":row["n"],"absolute_error_V":abs(row["electronic_minus_reference_V"])} for row in rows if abs(row["electronic_minus_reference_V"])>strict_reference_tolerance_V]
    sign=[]
    for row in rows:
        delta=row["delta_g_electronic_eV"];correct=absolute_reference_reduction_potential_V(delta,1,1.4);old=absolute_reference_reduction_potential_V(delta,1,-1.4)
        if abs(old-correct-2.8)>1e-12:raise AssertionError("Li sign regression failed")
        sign.append({"n":row["n"],"correct_plus_1p4_V":correct,"old_minus_1p4_V":old,"old_minus_correct_V":old-correct})
    all_minima=all(result["quality"].get("all_stationary_points_are_minima") is True for values in by_n.values() for result in values)
    all_rrho=all(result["quality"].get("all_rrho_thermochemistry_valid") is True for values in by_n.values() for result in values)
    status="reference_tolerance_failed" if failures else ("success" if all_rrho else "success_electronic_rrho_incomplete")
    summary={"schema_name":"born_haber.liec_summary","schema_version":"1.1.0","status":status,"calculation_quality":{"expected_jobs":12,"successful_electronic_jobs":12,"electronic_reference_cycle_complete":True,"all_stationary_points_are_minima":all_minima,"all_rrho_thermochemistry_valid":all_rrho,"all_hard_scientific_gates_passed":all_minima and all_rrho,"single_profile_signature":next(iter(signatures))},"reference_comparison_scope":{"level":"model_sensitivity_not_exact_reproduction","primary_comparison_quantity":"electronic Born-Haber potential (reference omits ZPE/entropy)","caveats":["Public reference structures are unavailable.","Reference calibration differs from requested +1.4 V Li convention.","Comparison is diagnostic unless strict tolerance is supplied.","RRHO values are omitted for any n whose retained states include a nonminimum."],"strict_tolerance_V":strict_reference_tolerance_V,"strict_failures":failures},"reference_electrode":profile["reference_electrode"],"li_reference_sign_regression":sign,"rows":rows,"ensembles":ensembles,"radical_assignments":radicals,"files":{"csv":str(csv_path.resolve()),"csv_sha256":file_sha256(csv_path),"comparison_svg":str(svg_path.resolve()),"comparison_svg_sha256":file_sha256(svg_path)}};summary_path=output/"liec_n_summary.json";atomic_json(summary_path,summary);return strict_json(summary_path)
