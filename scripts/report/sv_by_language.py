"""Paper-style singular-value curves (Golowich et al. 2025, Fig. 2/6), one figure per model, one curve per
language, for the n=2000 Wikipedia runs. The OLMo-2 1B figures also show the paper reproduction
(English olmo-mix-1124 wiki, n=10^4) when results/reproduction/olmo1b/analysis.json exists.

    python scripts/report/sv_by_language.py      # -> results/figures/sv_by_language/<model>.png
"""
import json
import re

import numpy as np

from lrm.config import EXPLORE_FIGS, RESULTS
from lrm.reproduction import fit_power_law_paper
from lrm.style import COLORS, INK, MUTED, ordered, plt

CACHE = RESULTS / "summary_cache"
OUT = EXPLORE_FIGS / "sv_by_language"
PROTOCOLS = {"chars50-200": "char 50–200 (paper protocol)", "tokens12-48": "token window 12–48"}
MODELS = {"olmo2-1b": "OLMo-2 1B", "olmo2-1b-stage1-step0-tokens0B": "OLMo-2 1B, step 0 (untrained)",
          "qwen3-0.6b": "Qwen3-0.6B", "olmo2-7b": "OLMo-2 7B", "qwen3-8b": "Qwen3-8B"}
REPRO = {"olmo2-1b": "olmo1b", "olmo2-1b-stage1-step0-tokens0B": "olmo1b-ckpt0", "olmo2-7b": "olmo7b"}
TAG = re.compile(r"wikipedia_(?P<model>.+)_(?P<lang>[a-z]{2})_(?P<proto>chars50-200|tokens12-48)_H2000_F2000_k50_s0")

runs = {}
for path in sorted(CACHE.glob("wikipedia_*_H2000_F2000_k50_s0*.json")):
    m = TAG.match(path.stem)
    if m:
        runs.setdefault(m["model"], {}).setdefault(m["proto"], {})[m["lang"]] = json.loads(path.read_text())["sv"]

OUT.mkdir(parents=True, exist_ok=True)
for model, by_proto in runs.items():
    protos = [p for p in PROTOCOLS if p in by_proto]
    fig, axes = plt.subplots(1, len(protos), figsize=(5.2 * len(protos), 4.4), squeeze=False, sharey=True)
    for ax, proto in zip(axes[0], protos):
        for lang in ordered(by_proto[proto]):
            s = np.asarray(by_proto[proto][lang])
            ax.loglog(np.arange(1, len(s) + 1), s, color=COLORS[lang], lw=1.6,
                      label=f"{lang}  α={fit_power_law_paper(s)[0]:.3f}")
        repro = RESULTS / "reproduction" / REPRO.get(model, "-") / "analysis.json"
        if proto == "chars50-200" and repro.exists():
            s = np.asarray(json.loads(repro.read_text())["sizes"]["1"]["sv"])
            ax.loglog(np.arange(1, len(s) + 1), s, color=INK, lw=1.4, ls="--",
                      label=f"en, olmo-mix wiki, n=10⁴  α={fit_power_law_paper(s)[0]:.3f}")
        i = np.array([10, 1000])
        ax.loglog(i, 0.8 * (i / 10) ** -0.5, color=MUTED, lw=1, ls=":", label="slope −1/2 (α = 0.5)")
        ax.set_title(PROTOCOLS[proto], fontsize=10)
        ax.set_xlabel("Singular value index")
        ax.legend(fontsize=8, frameon=False, loc="lower left")
    axes[0][0].set_ylabel("Normalized singular value")
    fig.suptitle(f"{MODELS.get(model, model)}: singular values of L_M,50(H, F), Wikipedia, n = 2000", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"{model}.png", dpi=150)
    plt.close(fig)
    print(OUT / f"{model}.png")
