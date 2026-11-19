"""Plot completed reproduction sizes and compare with the separate Wikipedia draw."""
import argparse
import json
from pathlib import Path

import pandas as pd

from lrm.config import ROOT
from lrm.style import plt


def load_table(directory):
    rows = [json.loads(p.read_text()) for p in directory.glob('n*.spectrum.json')]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([{k: d[k] for k in ('n_hist', 'n_fut', 'alpha', 'alpha_centered')}
                         for d in rows]).sort_values('n_hist')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'results/reproduction_scaling/olmo1b')
    args = ap.parse_args()
    config = json.loads((args.out / 'config.json').read_text())
    table = load_table(args.out)
    if table.empty:
        raise SystemExit('No completed reproduction spectra yet')
    table.to_csv(args.out / 'alpha_scaling.csv', index=False)
    complete = len(table) == len(config['sizes'])
    destination = ROOT / 'report/figures/main'
    destination.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout='constrained')
    for key, label, color in [('alpha', 'Raw α', '#2464a0'),
                              ('alpha_centered', 'History-centered α', '#b65b32')]:
        ax.plot(table.n_hist, table[key], 'o-', color=color, markersize=4, label=label)
    ax.axhline(.5, color='#777777', lw=1, linestyle='--', label='α = 0.5')
    ax.set(xscale='log', xlabel='n histories (log scale)', ylabel='Fitted α',
           title=f'OLMo-mix wiki reproduction · OLMo-2 1B · {"complete" if complete else "partial"} size curve')
    ax.legend(fontsize=9)
    fig.supxlabel('Saved paper-reproduction draw · k=50 · seed 0 · bf16\n'
                  'Leading n histories and min(n, 9929) futures; same corrected fit as Wikipedia.', fontsize=9)
    fig.savefig(destination / 'fig_reproduction_english_scaling.png', dpi=180)
    plt.close(fig)
    wiki = load_table(ROOT / 'results/wikipedia_scaling/olmo2-1b/en')
    if not wiki.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained', sharey=True)
        for ax, key, title in zip(axes, ['alpha', 'alpha_centered'], ['Raw α', 'History-centered α']):
            ax.plot(table.n_hist, table[key], 'o-', markersize=3, color='#2464a0',
                    label=f'OLMo-mix wiki reproduction ({len(table)}/{len(config["sizes"])} sizes)')
            ax.plot(wiki.n_hist, wiki[key], 's-', markersize=3, color='#b65b32',
                    label=f'English Wikipedia research (through n={int(wiki.n_hist.max()):,})')
            ax.axhline(.5, color='#777777', lw=.8, linestyle='--')
            ax.set(xscale='log', xlabel='n histories (log scale)', title=title)
            ax.legend(fontsize=8)
        axes[0].set_ylabel('Fitted α')
        fig.suptitle('English size scaling · OLMo-2 1B · separate nested draws')
        fig.supxlabel('Corpora, window sampling and prefixes differ; this comparison does not isolate a corpus effect.\n'
                      'Reproduction: n futures capped at 9,929. Wikipedia: n futures. Completed sizes only; one seed each.',
                      fontsize=9)
        fig.savefig(destination / 'fig_english_scaling_comparison.png', dpi=180)
        plt.close(fig)
        # The slide compares the paper's raw-alpha statistic; keep the centered
        # diagnostic in the report figure above.
        fig, ax = plt.subplots(figsize=(10, 4.6), layout='constrained')
        ax.plot(table.n_hist, table.alpha, 'o-', markersize=4, color='#2464a0',
                label='Paper reproduction · OLMo-mix wiki')
        ax.plot(wiki.n_hist, wiki.alpha, 's-', markersize=4, color='#b65b32',
                label='Our experiment · English Wikipedia')
        ax.axhline(.5, color='#777777', lw=1, linestyle='--', label='α = 0.5')
        ax.set(xscale='log', xlabel='n histories (log scale)', ylabel='Fitted raw α',
               title='English size scaling · OLMo-2 1B')
        ax.tick_params(labelsize=12)
        ax.xaxis.label.set_size(13)
        ax.yaxis.label.set_size(13)
        ax.title.set_size(15)
        ax.legend(fontsize=11, loc='lower right')
        fig.savefig(destination / 'fig_english_scaling_comparison_raw.png', dpi=180)
        plt.close(fig)
    print(f'{len(table)}/{len(config["sizes"])} reproduction spectra; figures written to {destination}')


if __name__ == '__main__':
    main()
