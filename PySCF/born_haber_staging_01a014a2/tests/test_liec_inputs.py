from __future__ import annotations
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from _bootstrap import PROJECT_ROOT
from born_haber.liec_inputs import _read_xyz, prepare_liec_conformers

class LiECInputTests(unittest.TestCase):
    def _source(self, root: Path, index: int) -> Path:
        payload = json.loads((PROJECT_ROOT / "validation_data" / "LiEC4_test_source.json").read_text(encoding="utf-8"))
        payload.update({"status": "success", "tag": f"SSIP_test_{index:02d}", "input_xyz_path": str((PROJECT_ROOT / "validation_data" / "LiEC4_test_source.xyz").resolve())})
        path = root / f"source_{index}.opt_q.json"; path.write_text(json.dumps(payload), encoding="utf-8"); return path
    def test_three_sources_make_twelve_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); sources = [self._source(root, index) for index in range(1, 4)]
            manifest_path = prepare_liec_conformers(sources, root / "prepared")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(Counter(job["n"] for job in manifest["jobs"]), Counter({1: 3, 2: 3, 3: 3, 4: 3}))
            self.assertEqual(len({job["tag"] for job in manifest["jobs"]}), 12)
            for job in manifest["jobs"]:
                elements, _ = _read_xyz(Path(job["xyz_path"])); n_ec = job["n"]
                self.assertEqual(Counter(elements), Counter({"Li": 1, "C": 3*n_ec, "H": 4*n_ec, "O": 3*n_ec}))
            self.assertEqual(prepare_liec_conformers(sources, root / "prepared", reuse_valid=True), manifest_path)
    def test_failed_source_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); sources = [self._source(root, index) for index in range(1, 4)]
            payload = json.loads(sources[1].read_text(encoding="utf-8")); payload["status"] = "failed"; sources[1].write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "did not succeed"): prepare_liec_conformers(sources, root / "prepared")

if __name__ == "__main__": unittest.main()
