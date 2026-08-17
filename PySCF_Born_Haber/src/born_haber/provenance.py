"""Pure hashing and atomic-JSON helpers with source provenance.

Source provenance
-----------------
Adapted on 2026-08-17 from the following pure functions in the direct-solvent
project, without importing that project at runtime:

* ``redox_common.py::atomic_write_json``
* ``redox_common.py::file_sha256``
* ``redox_common.py::geometry_sha256``
* ``redox_common.py::settings_signature``

Source file at review time:
``gpu4pyscf_redox_project/scripts/redox_common.py``.  The Born-Haber version
uses a general canonical JSON function and keeps phase/task identity separate
from direct stage/tag paths.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence


SOURCE_PROVENANCE = {
    "source_project": "gpu4pyscf_redox_project",
    "source_file": "scripts/redox_common.py",
    "source_functions": [
        "atomic_write_json",
        "file_sha256",
        "geometry_sha256",
        "settings_signature",
    ],
    "adapted_on": "2026-08-17",
}


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry_sha256(elements: Sequence[str], coordinates_angstrom: Sequence[Sequence[float]]) -> str:
    coordinates = [[round(float(value), 10) for value in row] for row in coordinates_angstrom]
    if len(elements) != len(coordinates) or any(len(row) != 3 for row in coordinates):
        raise ValueError("elements and Nx3 coordinates must have matching lengths")
    return canonical_sha256({"elements": list(elements), "xyz_angstrom": coordinates})


def atomic_write_json(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
