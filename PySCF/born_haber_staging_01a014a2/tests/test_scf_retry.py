from __future__ import annotations
import unittest
from _bootstrap import PROJECT_ROOT  # noqa: F401
from born_haber.backend import SCFConvergenceError, run_scf_with_retry

RETRY = {"level_shift_hartree": 0.2, "damping": 0.2, "retry_max_cycle": 150, "retry_diis_space": 12, "require_unshifted_cleanup": True}

class FakeSCF:
    def __init__(self, sequence: list[bool]) -> None:
        self.sequence = iter(sequence); self.converged = False; self.level_shift = 0.0
        self.damp = 0.0; self.max_cycle = 50; self.diis_space = 8; self.calls = 0
    def __call__(self, mol=None) -> float: return self.kernel()
    def kernel(self, dm0=None) -> float:
        self.calls += 1; self.converged = next(self.sequence); return -1.0 - self.calls / 100.0
    def make_rdm1(self): return [[float(self.calls)]]

class SCFRetryTests(unittest.TestCase):
    def test_retry_is_cleaned_up_unshifted(self) -> None:
        mf = FakeSCF([False, True, True])
        energy, summary = run_scf_with_retry(mf, RETRY)
        self.assertAlmostEqual(energy, -1.03)
        self.assertEqual([item["purpose"] for item in summary["attempts"]], ["physical_unshifted_initial", "stabilized_retry", "required_unshifted_cleanup"])
        self.assertEqual((mf.level_shift, mf.damp), (0.0, 0.0))
    def test_retry_exhaustion_fails(self) -> None:
        with self.assertRaises(SCFConvergenceError) as caught:
            run_scf_with_retry(FakeSCF([False, False]), RETRY)
        self.assertEqual(len(caught.exception.attempts), 2)

if __name__ == "__main__": unittest.main()
