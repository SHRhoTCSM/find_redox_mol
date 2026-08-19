from __future__ import annotations
import json, sys, tempfile, types, unittest
from collections import Counter
from pathlib import Path
from _bootstrap import PROJECT_ROOT
import born_haber.backend as backend
import born_haber.workflow as workflow
from born_haber.backend import SCFConvergenceError, read_last_xyz_frame, run_scf_with_retry, trajectory_callback
from born_haber.energy import absolute_reference_reduction_potential_V
from born_haber.liec_inputs import _read_xyz, prepare_liec_conformers
from born_haber.collect import _write_svg
from born_haber.workflow import load_liec_profile, validate_liec_profile

class FakeSCF:
    def __init__(self, sequence): self.sequence=iter(sequence);self.converged=False;self.level_shift=0.;self.damp=0.;self.max_cycle=50;self.diis_space=8;self.calls=0
    def __call__(self,mol=None): return self.kernel()
    def kernel(self,dm0=None): self.calls+=1;self.converged=next(self.sequence);return -1-self.calls/100
    def make_rdm1(self): return [[self.calls]]

class LiECWorkflowTests(unittest.TestCase):
    def test_profile_and_li_sign(self):
        profile=load_liec_profile(PROJECT_ROOT/"profiles"/"liec_pcm_33p6.json")
        self.assertEqual((profile["methods"]["geometry"]["basis"],profile["methods"]["energy"]["basis"]),("def2-svpd","def2-tzvpd"));self.assertEqual(profile["reference_electrode"]["absolute_potential_V"],1.4)
        self.assertEqual(profile["scf_retry"]["geometry_continuation_segments"],3)
        self.assertEqual(workflow._method_signature(profile),workflow._method_signature(backend.strict_json(PROJECT_ROOT/"profiles"/"liec_pcm_33p6.json")))
        self.assertEqual(profile["thermochemistry"]["imaginary_frequency_policy"],"record_nonminimum_and_continue_electronic");self.assertIs(profile["thermochemistry"]["allow_electronic_cycle_when_rrho_invalid"],True)
        broken=json.loads(json.dumps(profile));broken["reference_electrode"]["absolute_potential_V"]=-1.4
        with self.assertRaisesRegex(ValueError,r"\+1\.4 V"):validate_liec_profile(broken)
        broken=json.loads(json.dumps(profile));broken["thermochemistry"]["allow_electronic_cycle_when_rrho_invalid"]=False
        with self.assertRaisesRegex(ValueError,"continuation must be explicit"):validate_liec_profile(broken)
        for delta in (-2.,0.,3.):self.assertAlmostEqual(absolute_reference_reduction_potential_V(delta,1,-1.4)-absolute_reference_reduction_potential_V(delta,1,1.4),2.8)
    def test_scf_retry_cleanup(self):
        retry={"level_shift_hartree":.2,"damping":.2,"retry_max_cycle":150,"retry_diis_space":12,"require_unshifted_cleanup":True};mf=FakeSCF([False,True,True]);_,summary=run_scf_with_retry(mf,retry);self.assertEqual(len(summary["attempts"]),3);self.assertEqual((mf.level_shift,mf.damp),(0.,0.))
        with self.assertRaises(SCFConvergenceError):run_scf_with_retry(FakeSCF([False,False]),retry)
    def _source(self,root,index):
        payload=json.loads((PROJECT_ROOT/"validation_data"/"LiEC4_test_source.json").read_text(encoding="utf-8"));payload.update({"status":"success","tag":f"test_{index}","input_xyz_path":str((PROJECT_ROOT/"validation_data"/"LiEC4_test_source.xyz").resolve())});path=root/f"source_{index}.json";path.write_text(json.dumps(payload),encoding="utf-8");return path
    def test_three_sources_generate_twelve_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);sources=[self._source(root,i) for i in range(3)];manifest=json.loads(prepare_liec_conformers(sources,root/"prepared").read_text(encoding="utf-8"));self.assertEqual(Counter(x["n"] for x in manifest["jobs"]),Counter({1:3,2:3,3:3,4:3}));self.assertEqual(len({x["tag"] for x in manifest["jobs"]}),12)
            for job in manifest["jobs"]:
                elements,_=_read_xyz(Path(job["xyz_path"]));n=job["n"];self.assertEqual(Counter(elements),Counter({"Li":1,"C":3*n,"H":4*n,"O":3*n}))
    def test_single_gpu_default_and_electronic_only_plot(self):
        runner=(PROJECT_ROOT/"run_liec_n_pcm.sh").read_text(encoding="utf-8")
        self.assertIn('MAX_PARALLEL="${MAX_PARALLEL:-1}"',runner)
        rows=[{"n":n,"potential_electronic_V_vs_Li":0.1*n,"potential_rrho_V_vs_Li":None,"reference_potential_V_vs_Li":0.2*n} for n in range(1,5)]
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/"comparison.svg";_write_svg(target,rows);text=target.read_text(encoding="utf-8");self.assertIn("Born-Haber electronic",text);self.assertNotIn("Born-Haber RRHO",text)
    def test_geometry_continues_from_last_nonconverged_segment(self):
        calls=[]
        class FakeMol:
            natm=1
            def __init__(self,name):self.name=name
            def atom_symbol(self,index):return "H"
            def atom_coords(self,unit=None):return [[0.,0.,0.]]
            def __eq__(self,other):return isinstance(other,FakeMol) and self.name==other.name
            def __repr__(self):return self.name
        mol_initial=FakeMol("mol_initial");mol_after_100=FakeMol("mol_after_100");mol_converged=FakeMol("mol_converged")
        geometric_solver=types.ModuleType("pyscf.geomopt.geometric_solver")
        def fake_kernel(method,**kwargs):
            calls.append(kwargs["maxsteps"]);return (False,mol_after_100) if len(calls)==1 else (True,mol_converged)
        geometric_solver.kernel=fake_kernel
        pyscf=types.ModuleType("pyscf");pyscf.__path__=[]
        geomopt=types.ModuleType("pyscf.geomopt");geomopt.__path__=[]
        class FakeGate:
            def __init__(self,mf,retry):self.base=mf;self.atmlst=None;self._energy_scanner=mf
            def summary(self):return {"enabled":True,"geometry_evaluations":1,"scf_retry_attempts":0,"all_returned_gradients_scf_converged":True,"evaluations":[{"evaluation":1,"scf_converged":True,"gradient_evaluated":True,"attempts":[{"energy_hartree":-1.}]}]}
        class FakeMF:
            def __init__(self):self.mol=mol_initial;self.resets=[]
            def reset(self,mol):self.mol=mol;self.resets.append(mol)
        mf=FakeMF()
        modules={"pyscf":pyscf,"pyscf.geomopt":geomopt,"pyscf.geomopt.geometric_solver":geometric_solver}
        from unittest.mock import patch
        with patch.dict(sys.modules,modules),patch.object(backend,"_SCFConvergenceGatedGradientScanner",FakeGate),patch.object(backend,"release_accelerator_memory"):
            mol,info=backend.run_geometry_optimization(mf,maxsteps=100,retry={},callback=None)
        self.assertEqual(mol,mol_converged);self.assertEqual(calls,[100,100]);self.assertEqual(mf.resets,[mol_after_100]);self.assertEqual(info["segments_used"],2);self.assertEqual(info["scf_convergence_gate"]["geometry_evaluations"],2);self.assertEqual(info["segments"][1]["restart_density_source"],"previous_segment_converged_density")
    def test_geometry_exhaustion_keeps_segment_diagnostics(self):
        class FakeMol:
            natm=1
            def atom_symbol(self,index):return "H"
            def atom_coords(self,unit=None):return [[0.,0.,0.]]
        geometric_solver=types.ModuleType("pyscf.geomopt.geometric_solver");geometric_solver.kernel=lambda method,**kwargs:(False,method.mol)
        pyscf=types.ModuleType("pyscf");pyscf.__path__=[];geomopt=types.ModuleType("pyscf.geomopt");geomopt.__path__=[]
        class FakeMF:
            def __init__(self):self.mol=FakeMol()
            def reset(self,mol):self.mol=mol
        class FakeGate:
            def __init__(self,mf,retry):self._energy_scanner=mf
            def summary(self):return {"geometry_evaluations":1,"scf_retry_attempts":0,"all_returned_gradients_scf_converged":True,"evaluations":[{"evaluation":1,"scf_converged":True,"gradient_evaluated":True,"attempts":[]}]}
        modules={"pyscf":pyscf,"pyscf.geomopt":geomopt,"pyscf.geomopt.geometric_solver":geometric_solver}
        from unittest.mock import patch
        with patch.dict(sys.modules,modules),patch.object(backend,"_SCFConvergenceGatedGradientScanner",FakeGate),patch.object(backend,"release_accelerator_memory"):
            with self.assertRaises(backend.GeometryOptimizationError) as caught:backend.run_geometry_optimization(FakeMF(),maxsteps=2,retry={"geometry_continuation_segments":2})
        self.assertEqual(caught.exception.optimization_info["segments_used"],2);self.assertEqual(caught.exception.optimization_info["total_step_budget"],4)
    def test_truncated_final_trajectory_frame_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"trajectory.xyz";path.write_text("1\ncomplete\nH 0 0 0\n1\npartial\nH bad\n",encoding="utf-8")
            elements,coordinates=read_last_xyz_frame(path);self.assertEqual(elements,["H"]);self.assertEqual(coordinates,[[0.,0.,0.]])
    def test_resume_callback_preserves_checkpoint_before_first_gradient(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"trajectory.xyz";path.write_text("1\nold\nH 0 0 0\n",encoding="utf-8")
            trajectory_callback(path,"oxidized",preserve_existing=True)
            self.assertIn("old",path.read_text(encoding="utf-8"))
    def test_legacy_geometry_resume_survives_torn_checkpoint_pair(self):
        profile=load_liec_profile(PROJECT_ROOT/"profiles"/"liec_pcm_33p6.json");state={"charge":1,"spin_2s":0};seed_sha="seed";device="gpu"
        legacy_signature=backend.canonical_sha256({"state_name":"oxidized","state":state,"seed_sha256":seed_sha,"profile":workflow._method_signature(profile),"device":device})
        with tempfile.TemporaryDirectory() as directory:
            state_root=Path(directory)/"oxidized";state_root.mkdir();trajectory=state_root/"gas_opt_trajectory.xyz";trajectory.write_text("1\nold\nH 0 0 0\n1\nlatest\nH 1 0 0\n",encoding="utf-8")
            backend.atomic_json(state_root/"state_result.json",{"status":"failed","stage":"state:oxidized","input_signature":legacy_signature,"error":{"traceback":"... run_geometry_optimization ..."}})
            backend.atomic_xyz(state_root/"gas_opt_checkpoint.xyz",["H"],[[9.,0.,0.]],comment="torn")
            backend.atomic_json(state_root/"gas_opt_checkpoint.json",{"status":"valid","checkpoint_signature":"wrong","checkpoint_xyz_sha256":"wrong"})
            captured=[]
            class Stop(RuntimeError):pass
            def stop_after_resume(elements,coordinates,**kwargs):captured.append(coordinates);raise Stop("stop after resume selection")
            from unittest.mock import patch
            with patch.object(workflow,"make_mol",side_effect=stop_after_resume):
                with self.assertRaises(Stop):workflow.run_state(state_name="oxidized",state=state,elements=["H"],seed_coordinates=[[0.,0.,0.]],fragments=[],seed_sha256=seed_sha,profile=profile,output_dir=directory,device=device,force=False)
            self.assertEqual(captured,[[[1.,0.,0.]]]);failure=backend.strict_json(state_root/"state_result.json");self.assertIs(failure["resume"]["used"],True);self.assertEqual(failure["resume"]["source"],"legacy_trajectory")
    def test_legacy_geometry_resume_rejects_wrong_signature(self):
        previous={"status":"failed","stage":"state:oxidized","input_signature":"wrong","error":{"traceback":"run_geometry_optimization"}}
        self.assertFalse(workflow._legacy_geometry_failure(previous,"oxidized",("expected",)))

if __name__=="__main__":unittest.main()
