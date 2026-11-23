"""Plot alpha versus nested Wikipedia matrix size from completed spectra only.

  plot_wikipedia_scaling.py --out results/wikipedia_scaling/olmo2-1b/zh   # one language, raw and centered alpha
  plot_wikipedia_scaling.py --compare en fr zh                            # raw alpha of several languages
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import yaml
from lrm.config import ROOT
from lrm.style import plt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'results/wikipedia_scaling/olmo2-1b/en')
    ap.add_argument('--compare', nargs='+', metavar='LANG',
                    help='overlay the raw-alpha curves of these languages (complete runs under olmo2-1b/)')
    args = ap.parse_args()
    if args.compare:
        return compare(args.compare)
    config = json.loads((args.out / 'config.json').read_text())
    lang = config['lang']
    name = yaml.safe_load((ROOT / 'configs/languages.yaml').read_text())[lang]['name']
    results = [json.loads(p.read_text()) for p in args.out.glob('n*.spectrum.json')]
    if not results:
        raise SystemExit('No completed spectra yet')
    table = pd.DataFrame([{key: d[key] for key in ('n_hist', 'n_fut', 'alpha', 'alpha_centered')}
                          for d in results]).sort_values('n_hist')
    table.to_csv(args.out / 'alpha_scaling.csv', index=False)
    complete = len(results) == len(config['sizes'])
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout='constrained')
    for key, label, color in [('alpha', 'Raw α', '#2464a0'),
                              ('alpha_centered', 'History-centered α', '#b65b32')]:
        ax.plot(table.n_hist, table[key], 'o-', color=color, markersize=4, label=label)
    ax.axhline(.5, color='#777777', lw=1, linestyle='--', label='α = 0.5')
    ax.axvline(2500, color='#aaaaaa', lw=.8, linestyle=':')
    ax.set(xscale='log', xlabel='n histories = n futures (log scale)', ylabel='Fitted α',
           title=f"{name} Wikipedia · OLMo-2 1B · {'complete' if complete else 'partial'} size curve")
    ax.legend(loc='best', fontsize=9)
    fig.supxlabel(f'20231101.{lang} · 12–48-token windows · k=50 · seed 0 · bf16\n'
                  'Nested leading submatrices of one 10K draw; no sampling uncertainty. Dotted line: n=2500.',
                  fontsize=9)
    suffix = 'english' if lang == 'en' else lang  # keep the existing English file name
    destination = ROOT / f'report/figures/main/fig_wikipedia_{suffix}_scaling.png'
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    print(f'{len(results)}/{len(config["sizes"])} spectra; wrote {destination}')


def compare(langs):
    names = yaml.safe_load((ROOT / 'configs/languages.yaml').read_text())
    colors = ['#2464a0', '#b65b32', '#3a8a4f', '#7b4fa0', '#a08a24']
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout='constrained')
    for lang, color in zip(langs, colors):
        table = pd.read_csv(ROOT / f'results/wikipedia_scaling/olmo2-1b/{lang}/alpha_scaling.csv')
        ax.plot(table.n_hist, table.alpha, 'o-', color=color, markersize=4,
                label=f"{names[lang]['name']} (n=10,000: {table.alpha.iloc[-1]:.3f})")
    ax.axhline(.5, color='#777777', lw=1, linestyle='--', label='α = 0.5')
    ax.set(xscale='log', xlabel='n histories = n futures (log scale)', ylabel='Fitted raw α',
           title='Wikipedia · OLMo-2 1B · raw α versus matrix size')
    ax.legend(loc='best', fontsize=9)
    fig.supxlabel('20231101 dumps · 12–48-token windows · k=50 · seed 0 · bf16\n'
                  'Nested leading submatrices of one 10K draw per language; no sampling uncertainty.', fontsize=9)
    destination = ROOT / 'report/figures/main/fig_wikipedia_scaling_by_language.png'
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    print(f'wrote {destination}')


if __name__ == '__main__':
    main()
