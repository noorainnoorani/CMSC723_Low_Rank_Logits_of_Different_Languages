"""Recompute alpha from the seed-variability matrices (or saved singular values), then plot each language across seeds.

Singular values are saved next to the CSV (<stem>_sv.npz), so a later change to the fit only needs --sv."""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lrm.arrays import array_exists, load_array
from lrm.analysis import fit_power_law, normalized_sv
from lrm.config import CONFIG, MATRIX_DIR, ROOT
from lrm.style import COLORS

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--model', default='olmo2-1b')
p.add_argument('--langs', nargs='+', default=CONFIG['wikipedia_langs'])
p.add_argument('--stem', default='fixed48_alpha_300seeds', help='output file stem')
p.add_argument('--length', default='fixed48', help='length protocol in the matrix name, e.g. tokens12-48')
p.add_argument('--seeds', type=int, default=300)
p.add_argument('--n', type=int, default=300, help='histories = futures per matrix (matrix names and title)')
p.add_argument('--csv', nargs='+', help='plot existing alpha CSVs (all languages) instead of recomputing from matrices')
p.add_argument('--sv', nargs='+', help='refit alpha from saved <stem>_sv.npz files instead of recomputing SVDs')
p.add_argument('--full-names', action='store_true', help='label the x axis with rotated English language names')
p.add_argument('--keep-missing', action='store_true', help='keep all 23 reference language positions; missing results stay blank')
a = p.parse_args()
NAMES = dict(en='English', fr='French', es='Spanish', de='German', sw='Swahili', ru='Russian', ko='Korean',
             ja='Japanese', zh='Chinese', ar='Arabic', el='Greek', km='Khmer', te='Telugu')

out = ROOT / 'results' / 'seed_variability'
out.mkdir(parents=True, exist_ok=True)
MODEL_NAMES = {'olmo2-1b': 'OLMo-2 1B', 'olmo2-7b': 'OLMo-2 7B', 'qwen3-0.6b': 'Qwen3-0.6B-Base'}
rows, svs = [], []
for f in a.sv or []:
    z = np.load(f)
    for lang, seed, s in zip(z['lang'], z['seed'], z['sv']):
        rows.append(dict(lang=str(lang), seed=int(seed), alpha=fit_power_law(s)[0])); svs.append((str(lang), int(seed), s))
for lang in ([] if a.csv or a.sv else a.langs):
    for seed in range(a.seeds):
        tag = f'wikipedia_{a.model}_{lang}_{a.length}_H{a.n}_F{a.n}_k50_s{seed}_bfloat16'
        path = (MATRIX_DIR if a.length == 'fixed48' else MATRIX_DIR / 'token_window_seeds') / f'{tag}.npy'
        if not array_exists(path):
            raise SystemExit(f'Missing matrix: {path}')
        M = load_array(path)
        assert M.shape == (CONFIG['n'], CONFIG['n'] * CONFIG['k']) and np.isfinite(M).all()
        s = normalized_sv(M)
        rows.append(dict(lang=lang, seed=seed, alpha=fit_power_law(s)[0])); svs.append((lang, seed, s))
df = pd.concat([pd.read_csv(f)[['lang', 'seed', 'alpha']] for f in a.csv]) if a.csv else pd.DataFrame(rows)
df['seed'] = df.seed.astype(int)
if svs:
    np.savez_compressed(out / f'{a.stem}_sv.npz', lang=np.array([x[0] for x in svs]),
                        seed=np.array([x[1] for x in svs]), sv=np.stack([x[2] for x in svs]))
if not a.csv:  # with --csv the inputs are only plotted, never rewritten
    df.to_csv(out / f'{a.stem}.csv', index=False)
reference = pd.concat([pd.read_csv(out / f'token_window_alpha_100seeds{suffix}.csv')
                       for suffix in ('', '_extra')])
reference_order = reference.groupby('lang').alpha.mean().sort_values().index.tolist()
unknown = set(df.lang) - set(reference_order)
if unknown:
    raise SystemExit(f'Languages missing from the ordering reference: {sorted(unknown)}')
langs = [lang for lang in reference_order if a.keep_missing or lang in set(df.lang)]
fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(langs)), 4))
values = [df[df.lang == lang].alpha.to_numpy() for lang in langs]
present = [(i, lang, v) for i, (lang, v) in enumerate(zip(langs, values), 1) if len(v)]
ax.boxplot([v for _, _, v in present], positions=[i for i, _, _ in present],
           manage_ticks=False, showfliers=False)
ax.set_xticks(range(1, len(langs) + 1), [NAMES.get(l, l) for l in langs] if a.full_names else langs)
ax.set_xlim(.4, len(langs) + .6)
if a.full_names:
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right', rotation_mode='anchor')
for i, (lang, v) in enumerate(zip(langs, values), 1):
    ax.scatter(i + np.linspace(-.12, .12, len(v)), v, s=18, color=COLORS[lang])
window = ('history=future=48 tokens' if a.length == 'fixed48' else
          '50–200-character window' if a.length == 'chars50-200' else f'{a.length} token window')
ax.set(xlabel='Language', ylabel='α', title=f'{MODEL_NAMES.get(a.model, a.model)} · {window} · n={a.n} · bf16 · {df.seed.nunique()} sampling seeds')
missing = [lang for lang, v in zip(langs, values) if not len(v)]
note = 'Order: mean α in OLMo-2 1B, n=300, 100 token-window seeds.'
if missing:
    note += f' Blank: {", ".join(missing)} (no results).'
fig.supxlabel(note, fontsize=9)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(out / f'{a.stem}.{ext}', dpi=200)
print(df.groupby('lang').alpha.agg(['mean', 'std', 'min', 'max']).reindex(langs))
