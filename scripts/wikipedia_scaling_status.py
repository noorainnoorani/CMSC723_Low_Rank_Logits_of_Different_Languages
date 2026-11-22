"""Durable Wikipedia scaling progress and throughput; CPU only, no torch import."""
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

lang = sys.argv[1] if len(sys.argv) > 1 else "en"  # usage: wikipedia_scaling_status.py [lang]
root = Path(__file__).resolve().parents[1] / "results/wikipedia_scaling/olmo2-1b" / lang
config = json.loads((root / "config.json").read_text())
total = config["n_hist"] * config["n_fut"]
saved = sum(json.loads(p.read_text())["pairs"] for p in root.glob("blocks/*/progress.json"))
rates = []
for p in sorted(root.glob("worker-*.json")):
    d = json.loads(p.read_text())
    rate = d["pairs"] / max(d["seconds"], 1e-6)
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(d["updated_at"])).total_seconds()
    if age < 600:
        rates.append(rate)
    print(f"{d['worker']}: {d['pairs']:,} pairs, {d['blocks']} blocks, {rate:.0f} pairs/s; updated {age:.0f}s ago")
print(f"Saved: {saved:,}/{total:,} pairs ({saved / total:.2%})")
if rates and saved < total:
    print(f"Inference ETA from active workers: {(total - saved) / sum(rates) / 3600:.2f} h "
          "(early-stage estimate; excludes spectra)")
for p in sorted(root.glob("n*.spectrum.json"), key=lambda p: int(p.name.split('.')[0][1:])):
    d = json.loads(p.read_text())
    print(f"n={d['n_hist']}: alpha={d['alpha']:.6f} centered={d['alpha_centered']:.6f}")
print(f"Finished: {(root / 'done.json').exists()}")
