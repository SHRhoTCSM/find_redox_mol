import json
from pathlib import Path

root = Path("runs/liec_n_pcm")

for path in sorted(root.glob("n*/conformer_*/conformer_result.json")):
    data = json.loads(path.read_text())
    if data.get("status") == "success":
        continue
    error = data.get("error", {})
    job = path.parent.relative_to(root)
    message = str(error.get("message", "")).replace("\n", " ")
    print(f"{job}: stage={data.get('stage')}")
    print(f"  {error.get('type')}: {message[:1000]}")