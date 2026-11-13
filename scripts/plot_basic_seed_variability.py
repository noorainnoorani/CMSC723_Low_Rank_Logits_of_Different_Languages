"""Recompute alpha from the basic matrices, then plot each language across seeds."""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lrm.analysis import fit_power_law, normalized_sv
from lrm.config import CONFIG, MATRIX_DIR, ROOT

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--langs', nargs='+', default=CONFIG['wikipedia_langs'])
p.add_argument('--stem', default='fixed48_alpha_300seeds', help='output file stem')
p.add_argument('--length', default='fixed48', help='length protocol in the matrix name, e.g. tokens12-48')
p.add_argument('--seeds', type=int, default=300)
p.add_argument('--csv', nargs='+', help='plot existing alpha CSVs (all languages) instead of recomputing from matrices')
p.add_argument('--full-names', action='store_true', help='label the x axis with rotated English language names')
a = p.parse_args()
NAMES = dict(en='English', fr='French', es='Spanish', de='German', sw='Swahili', ru='Russian', ko='Korean',
             ja='Japanese', zh='Chinese', ar='Arabic', el='Greek', km='Khmer', te='Telugu')

rows = []
for lang in ([] if a.csv else a.langs):
    for seed in range(a.seeds):
        tag = f'wikipedia_olmo2-1b_{lang}_{a.length}_H300_F300_k50_s{seed}_bfloat16'
        path = (MATRIX_DIR if a.length == 'fixed48' else MATRIX_DIR / 'token_window_seeds') / f'{tag}.npy'
        if not path.exists():
            raise SystemExit(f'Missing matrix: {path}')
        M = np.load(path)
        assert M.shape == (CONFIG['n'], CONFIG['n'] * CONFIG['k']) and np.isfinite(M).all()
        rows.append(dict(lang=lang, seed=seed, alpha=fit_power_law(normalized_sv(M))[0]))
df = pd.concat([pd.read_csv(f)[['lang', 'seed', 'alpha']] for f in a.csv]) if a.csv else pd.DataFrame(rows)
df['seed'] = df.seed.astype(int)
out = ROOT / 'results' / 'seed_variability'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / f'{a.stem}.csv', index=False)
langs = df.groupby('lang').alpha.mean().sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(langs)), 4))
values = [df[df.lang == lang].alpha.to_numpy() for lang in langs]
ax.boxplot(values, tick_labels=[NAMES.get(l, l) for l in langs] if a.full_names else langs, showfliers=False)
if a.full_names:
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right', rotation_mode='anchor')
for i, v in enumerate(values, 1):
    ax.scatter(i + np.linspace(-.12, .12, len(v)), v, s=18)
window = 'history=future=48 tokens' if a.length == 'fixed48' else f'{a.length} token window'
ax.set(xlabel='Language', ylabel='α', title=f'OLMo-2 1B · {window} · bf16 · {df.seed.nunique()} sampling seeds')
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(out / f'{a.stem}.{ext}', dpi=200)
print(df.groupby('lang').alpha.agg(['mean', 'std', 'min', 'max']).loc[langs])
