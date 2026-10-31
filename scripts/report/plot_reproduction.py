"""Plot the paper reproduction from its saved analyses: OLMo-2 1B with its downsized matrices, and the
full matrices of every model with a finished analysis."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lrm.reproduction import OUT

root = Path(__file__).resolve().parents[2]
models = {'olmo1b': 'OLMo-2 1B', 'olmo1b-ckpt0': 'OLMo-2 1B, step 0', 'llama1b': 'Llama-3.2 1B',
          'gemma1b': 'Gemma-3 1B', 'mamba1.4b': 'Mamba 1.4B', 'olmo7b': 'OLMo-2 7B'}


def load(model):
    path = OUT / model / 'analysis.json'
    return json.loads(path.read_text()) if path.exists() else None


def panels(title):
    fig, (spectrum, kl) = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    spectrum.set(xlabel='Singular-value index', ylabel='Normalized singular value', title='Singular-value spectra')
    kl.set(xlabel='Approximation rank', ylabel='Restricted KL (nats)', title='Rank approximation error')
    for ax in (spectrum, kl):
        ax.grid(True, which='both', alpha=0.2)
    fig.suptitle(title)
    return fig, spectrum, kl


def draw(spectrum, kl, item, color, label):
    sv = np.asarray(item['sv'])
    spectrum.loglog(np.arange(2, len(sv) + 1), sv[1:], color=color, label=label)
    ranks = np.array(sorted(map(int, item['kl_exact'])))
    kl.loglog(ranks, [item['kl_exact'][str(r)] for r in ranks], marker='o', markersize=3, color=color, label=label)


data = load('olmo1b')
fig, spectrum, kl = panels('OLMo-2 1B: reproduction on OLMo mix wiki')
for factor, color in zip((16, 8, 4, 2, 1), plt.cm.viridis(np.linspace(0.1, 0.85, 5))):
    draw(spectrum, kl, data['sizes'][str(factor)], color, 'full' if factor == 1 else f'{factor}× fewer entries')
spectrum.legend(fontsize=8)
fig.savefig(root / 'results/figures/reproduction_olmo1b.png', dpi=160)

done = {m: d for m in models if (d := load(m))}
fig, spectrum, kl = panels('Full 10,000-history matrices, OLMo mix wiki')
for (model, d), color in zip(done.items(), plt.cm.tab10.colors):
    item = d['sizes']['1']
    draw(spectrum, kl, item, color, f"{models[model]} (α, paper fit = {item['alpha']:.3f})")
spectrum.legend(fontsize=8)
fig.savefig(root / 'results/figures/reproduction_models.png', dpi=160)
