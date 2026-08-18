from __future__ import annotations
import unittest
from _bootstrap import PROJECT_ROOT  # noqa: F401
from born_haber.collect import _fingerprint_rms, _pair_distance_fingerprint

class CollectionHelperTests(unittest.TestCase):
    def test_distance_fingerprint_is_rigid_body_invariant(self) -> None:
        elements = ["Li", "O", "C"]
        first = [[0, 0, 0], [1, 0, 0], [1, 2, 0]]
        second = [[5, -1, 3], [5, 0, 3], [3, 0, 3]]
        self.assertAlmostEqual(_fingerprint_rms(_pair_distance_fingerprint(elements, first), _pair_distance_fingerprint(elements, second)), 0.0, places=12)

if __name__ == "__main__": unittest.main()
