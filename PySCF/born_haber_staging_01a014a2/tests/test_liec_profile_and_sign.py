from __future__ import annotations
import json
import unittest
from _bootstrap import PROJECT_ROOT
from born_haber.energy import absolute_reference_reduction_potential_V
from born_haber.workflow import load_liec_profile, validate_liec_profile

class LiECProfileAndSignTests(unittest.TestCase):
    def test_requested_method_and_positive_li_reference(self) -> None:
        profile = load_liec_profile(PROJECT_ROOT / "profiles" / "liec_pcm_33p6.json")
        self.assertEqual(profile["methods"]["geometry"]["basis"], "def2-svpd")
        self.assertEqual(profile["methods"]["frequency"]["basis"], "def2-svpd")
        self.assertEqual(profile["methods"]["energy"]["basis"], "def2-tzvpd")
        self.assertEqual(profile["solution"]["epsilon"], 33.6)
        self.assertEqual(profile["reference_electrode"]["absolute_potential_V"], 1.4)
        self.assertTrue(profile["scf_retry"]["gate_every_geometry_gradient"])

    def test_old_li_sign_is_rejected(self) -> None:
        profile = json.loads((PROJECT_ROOT / "profiles" / "liec_pcm_33p6.json").read_text(encoding="utf-8"))
        profile["reference_electrode"]["absolute_potential_V"] = -1.4
        with self.assertRaisesRegex(ValueError, r"must be \+1\.4 V"):
            validate_liec_profile(profile)

    def test_sign_fix_is_exactly_2p8_v(self) -> None:
        for delta_g in (-3.0, -1.4, 0.0, 0.75, 4.2):
            corrected = absolute_reference_reduction_potential_V(delta_g, 1, 1.4)
            old_bug = absolute_reference_reduction_potential_V(delta_g, 1, -1.4)
            self.assertAlmostEqual(old_bug - corrected, 2.8, places=12)

if __name__ == "__main__": unittest.main()
