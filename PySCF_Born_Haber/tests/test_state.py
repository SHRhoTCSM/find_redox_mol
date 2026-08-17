from __future__ import annotations

import unittest

import _bootstrap  # noqa: F401

from born_haber.state import validate_charge_spin_parity


class StateParityTests(unittest.TestCase):
    def test_liec3pf6_q0_to_qm1_parity(self) -> None:
        # Li C9 H12 O9 P F6 has total nuclear charge 210.
        self.assertEqual(validate_charge_spin_parity(210, 0, 0), 210)
        self.assertEqual(validate_charge_spin_parity(210, -1, 1), 211)

    def test_wrong_spin_parity_fails(self) -> None:
        with self.assertRaises(ValueError):
            validate_charge_spin_parity(210, -1, 0)


if __name__ == "__main__":
    unittest.main()
