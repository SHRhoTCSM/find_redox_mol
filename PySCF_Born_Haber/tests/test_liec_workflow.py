from __future__ import annotations
import json, tempfile, unittest
from collections import Counter
from pathlib import Path
from _bootstrap import PROJECT_ROOT
from born_haber.backend import SCFConvergenceError, run_scf_with_retry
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

if __name__=="__main__":unittest.main()
