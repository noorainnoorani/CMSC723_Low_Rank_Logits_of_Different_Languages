"""Plot the completed OLMo-2 1B reproduction from its saved analysis."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
data = json.loads((root / 'results/reproduction/olmo1b/analysis.json').read_text())
fig, (spectrum, kl) = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
colors = plt.cm.viridis(np.linspace(0.1, 0.85, 5))
for factor, color in zip((16, 8, 4, 2, 1), colors):
    item = data['sizes'][str(factor)]
    sv = np.asarray(item['sv'])
    label = 'full' if factor == 1 else f'{factor}× fewer entries'
    spectrum.loglog(np.arange(2, len(sv) + 1), sv[1:], color=color, label=label)
    ranks = np.array(sorted(map(int, item['kl_exact'])))
    kl.loglog(ranks, [item['kl_exact'][str(r)] for r in ranks], marker='o', markersize=3, color=color, label=label)
spectrum.set(xlabel='Singular-value index', ylabel='Normalized singular value', title='Singular-value spectra')
kl.set(xlabel='Approximation rank', ylabel='Restricted KL (nats)', title='Rank approximation error')
spectrum.legend(fontsize=8)
for ax in (spectrum, kl):
    ax.grid(True, which='both', alpha=0.2)
fig.suptitle('OLMo-2 1B: reproduction on OLMo mix wiki')
out = root / 'results/figures/reproduction_olmo1b.png'
fig.savefig(out, dpi=160)
