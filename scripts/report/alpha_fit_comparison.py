"""Before/after table for the 2026-11-13 alpha-fit change (legacy fit -> paper App. A.1.1 fit).

Reads the legacy values kept by the refit scripts and writes results/alpha_refit/:
  summary_cache.csv   one row per matrix in results/summary_cache (alpha, centered, downsized)
  seed_variability.csv per-language medians of every seed CSV, old vs new, with ranks
  overview.csv        mean / min / max change per result family
"""
import json
import numpy as np
import pandas as pd
from lrm.config import MATRIX_DIR, ROOT

OUT = ROOT / "results" / "alpha_refit"; OUT.mkdir(parents=True, exist_ok=True)
fam = []

rows = []
for c in sorted((MATRIX_DIR.parent / "summary_cache").glob("*.json")):
    d = json.loads(c.read_text())
    if "legacy_fit" not in d:  # computed after the fit change; nothing to compare
        continue
    L = d["legacy_fit"]
    r = dict(tag=c.stem, alpha_old=L["alpha"], alpha_new=d["alpha"],
             alpha_centered_old=L["alpha_centered"], alpha_centered_new=d["alpha_centered"])
    for f, v in d["downsized"].items():
        r[f"alpha_down{f}_old"], r[f"alpha_down{f}_new"] = L["downsized"][f], v["alpha"]
    rows.append(r)
sc = pd.DataFrame(rows)
sc.to_csv(OUT / "summary_cache.csv", index=False)
for col in ["alpha", "alpha_centered", "alpha_down2", "alpha_down4", "alpha_down8"]:
    d = sc[col + "_new"] - sc[col + "_old"]
    fam.append(dict(family=f"summary_cache {col}", n=len(d), mean=d.mean(), min=d.min(), max=d.max()))

seed_rows = []
for f in sorted((ROOT / "results" / "seed_variability").glob("*.csv")):
    df = pd.read_csv(f)
    if "alpha_legacy" not in df:
        continue
    lang = "lang" if "lang" in df else "language"
    d = df.alpha - df.alpha_legacy
    fam.append(dict(family=f"seed {f.stem}", n=len(d), mean=d.mean(), min=d.min(), max=d.max()))
    g = df.groupby(lang).agg(median_old=("alpha_legacy", "median"), median_new=("alpha", "median"),
                             sd_old=("alpha_legacy", "std"), sd_new=("alpha", "std"))
    g["rank_old"] = g.median_old.rank().astype(int); g["rank_new"] = g.median_new.rank().astype(int)
    g["change"] = g.median_new - g.median_old
    seed_rows.append(g.reset_index().rename(columns={lang: "lang"}).assign(csv=f.stem))
pd.concat(seed_rows).to_csv(OUT / "seed_variability.csv", index=False)

sub = pd.read_csv(ROOT / "results" / "tables" / "subsample.csv")
if "alpha_legacy" in sub:
    d = sub.alpha - sub.alpha_legacy
    fam.append(dict(family="subsample alpha", n=len(d), mean=d.mean(), min=d.min(), max=d.max()))

notes = json.loads((ROOT / "results" / "precision" / "notes.json").read_text())
for key in ("alpha_vs_n", "alpha_vs_k"):
    if "legacy_" + key in notes:
        d = np.array([notes[key][l][x] - notes["legacy_" + key][l][x] for l in notes[key] for x in notes[key][l]])
        fam.append(dict(family=f"pilot {key}", n=len(d), mean=d.mean(), min=d.min(), max=d.max()))

ov = pd.DataFrame(fam); ov.to_csv(OUT / "overview.csv", index=False)
pd.set_option("display.width", 200)
print(ov.round(4).to_string(index=False))
