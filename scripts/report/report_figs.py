"""Build the report table and figures from saved summaries, without repeating SVDs.

Legacy subsampling rows apply only to the original fp32 pilot runs. New runs without
subsampling estimates retain missing SDs rather than borrowing a different size's SD.
"""
import json

import numpy as np
import pandas as pd

from lrm import figures
from lrm.config import MAIN_FIGS, MATRIX_DIR, TABLES
from lrm.runs import load_runs

runs = list(load_runs())
subsamples = pd.read_csv(TABLES / 'subsample.csv')
if 'tag' not in subsamples:
    pilot = {(m['protocol'], m['model'], m['lang'], m['seed']): m['tag']
             for m, _ in runs if m['n_hist'] <= 300 and m.get('dtype', 'float32') == 'float32'}
    subsamples['tag'] = [pilot[(r.protocol, r.model, r.lang, r.seed)] for r in subsamples.itertuples()]
spread = subsamples.groupby('tag').alpha.agg(sd=lambda x: x.std(ddof=0), reps='count')
rows = []
for m, _ in runs:
    cache = MATRIX_DIR.parent / 'summary_cache' / f"{m['tag']}.json"
    summary = json.loads(cache.read_text())
    uncertainty = spread.loc[m['tag']] if m['tag'] in spread.index else None
    rows.append(dict(
        tag=m['tag'], protocol=m['protocol'], model=m['model'], base_model=m['base_model'],
        lang=m['lang'], seed=m['seed'], n=m['n_hist'], n_fut=m['n_fut'], k=m['k'],
        dtype=m.get('dtype', 'float32'), token_matched_to=m.get('token_matched_to'),
        alpha=summary['alpha'], alpha_centered=summary['alpha_centered'],
        alpha_sub_sd=float(uncertainty.sd) if uncertainty is not None else np.nan,
        alpha_sub_reps=int(uncertainty.reps) if uncertainty is not None else 0,
        eff_rank_centered=summary['eff_rank_centered'], sigma1_share=summary['sigma1_share'],
        rank90_centered=summary['rank90_centered'], rank99_centered=summary['rank99_centered'],
        hist_tokens=float(np.mean(m['hist_tokens'])), fut_tokens=float(np.mean(m['fut_tokens'])),
        **{f"kl_r{e['rank']}": e['kl'] for e in summary['errors']},
        is_reference_reuse=False,
    ))
table = pd.DataFrame(rows)
# All runs are bf16; drop any leftover fp32 run of the same condition so each condition has one row.
rerun = table.duplicated(['protocol', 'model', 'lang', 'n', 'seed'], keep=False) & (table.dtype == 'float32')
table = table[~rerun].reset_index(drop=True)
# English uses the same char-protocol matrix as the token-matched reference, at each size/dtype.
for (model, n, dtype, seed), group in table[table.protocol == 'char, token-matched'].groupby(['model', 'n', 'dtype', 'seed']):
    for ref in set(group.token_matched_to.dropna()) - set(group.lang):
        row = table[(table.model == model) & (table.n == n) & (table.dtype == dtype)
                    & (table.seed == seed) & (table.protocol == 'char (paper)') & (table.lang == ref)].copy()
        assert len(row) == 1
        row['protocol'], row['token_matched_to'], row['is_reference_reuse'] = 'char, token-matched', ref, True
        table = pd.concat([table, row], ignore_index=True)
table.to_csv(TABLES / 'report_table.csv', index=False)

MAIN_FIGS.mkdir(parents=True, exist_ok=True)
plots = [
    ('fig1_alpha_by_protocol', figures.alpha_by_protocol(table)),
    ('fig2_alpha_vs_competence', figures.alpha_vs_competence(table, figures.load_measurement('parallel_bits'))),
    ('fig3_hidden_vs_logit', figures.hidden_vs_logit(table, figures.load_measurement('hidden_geometry'))),
    ('fig4_scale_and_model_size', figures.scale_and_model_size(table)),
    ('fig5_training_baseline', figures.training_baseline(table)),
    ('fig5_training_baseline_token', figures.training_baseline(table, ['token window'])),
    ('fig6_rank_and_kl', figures.rank_and_kl(table)),
    ('fig6a_centering_effect', figures.centering_effect()),
    ('fig6b_centered_spectra', figures.centered_spectra()),
    ('fig6c_restricted_kl', figures.restricted_kl(table)),
]
for name, fig in plots:
    fig.savefig(MAIN_FIGS / f'{name}.png', dpi=150)
    figures.plt.close(fig)
print(f'Wrote {len(table)} rows: {len(runs)} matrices + {int(table.is_reference_reuse.sum())} reused reference rows.')
print(f'Subsampling SDs: {int(table.alpha_sub_sd.notna().sum())} rows; all other rows are point estimates.')
print(table[table.n == 2000].pivot_table(index=['model', 'protocol'], columns='lang', values='alpha').round(3).to_string())
