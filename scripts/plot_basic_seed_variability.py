"""Recompute alpha from the basic matrices, then plot each language across seeds."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lrm.analysis import fit_power_law, normalized_sv
from lrm.config import CONFIG, MATRIX_DIR, ROOT


rows = []
for lang in CONFIG['wikipedia_langs']:
    for seed in range(300):
        tag = f'wikipedia_olmo2-1b_{lang}_fixed48_H300_F300_k50_s{seed}_bfloat16'
        path = MATRIX_DIR / f'{tag}.npy'
        if not path.exists():
            raise SystemExit(f'Missing matrix: {path}')
        M = np.load(path)
        assert M.shape == (CONFIG['n'], CONFIG['n'] * CONFIG['k']) and np.isfinite(M).all()
        rows.append(dict(lang=lang, seed=seed, alpha=fit_power_law(normalized_sv(M))[0]))
df = pd.DataFrame(rows)
out = ROOT / 'results' / 'seed_variability'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'fixed48_alpha_300seeds.csv', index=False)
langs = CONFIG['wikipedia_langs']
fig, ax = plt.subplots(figsize=(7, 4))
values = [df[df.lang == lang].alpha.to_numpy() for lang in langs]
ax.boxplot(values, tick_labels=langs, showfliers=False)
for i, v in enumerate(values, 1):
    ax.scatter(i + np.linspace(-.12, .12, len(v)), v, s=18)
ax.set(xlabel='Language', ylabel='α', title='OLMo-2 1B · history=future=48 tokens · bf16 · 300 sampling seeds')
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(out / f'fixed48_alpha_300seeds.{ext}', dpi=200)
print(df.groupby('lang').alpha.agg(['mean', 'std', 'min', 'max']))
