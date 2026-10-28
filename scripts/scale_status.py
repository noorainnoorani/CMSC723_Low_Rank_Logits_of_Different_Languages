"""Print durable progress without importing torch or allocating a GPU."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results" / "scale10k"
found = False
for path in sorted(root.glob("*/*/progress.json")):
    found = True
    state = json.loads(path.read_text())
    owner_path = path.parent / "owner.json"
    owner = json.loads(owner_path.read_text()) if owner_path.exists() else {}
    target = owner.get("target", state["shape"][0])
    completed = sum(min(n, target) for n in state["done_futures"][:target])
    print(f"{path.parent.parent.name}/{path.parent.name}: "
          f"last worker={owner.get('worker', '?')} target={target} "
          f"saved={completed:,}/{target**2:,} pairs ({completed / target**2:.1%}) "
          f"updated={state['updated_at']}")
    for spectrum in sorted(path.parent.glob("n*.spectrum.json"),
                           key=lambda p: int(p.name.split(".")[0][1:])):
        n = int(spectrum.name.split(".")[0][1:])
        s = json.loads(spectrum.read_text())
        print(f"  n={n}: alpha={s['alpha']:.6f} centered={s['alpha_centered']:.6f}")
if not found:
    print("No matrix checkpoints yet. Check logs/scale10k/gpu{4,5}.log for data preparation/startup.")
