"""Plot alpha versus nested Wikipedia matrix size from completed spectra only.

  plot_wikipedia_scaling.py --compare en zh fr                            # raw alpha of several languages
  plot_wikipedia_scaling.py --out results/wikipedia_scaling/olmo2-1b/zh   # one language, raw alpha
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import yaml
from lrm.config import ROOT
from lrm.style import COLORS, plt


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
    ax.plot(table.n_hist, table.alpha, 'o-', color=COLORS[lang], markersize=4, label='Raw α')
    ax.axhline(.5, color='#777777', lw=1, linestyle='--', label='α = 0.5')
    ax.axvline(2500, color='#aaaaaa', lw=.8, linestyle=':')
    ax.set(xscale='log', xlabel='n histories = n futures (log scale)', ylabel='Fitted raw α',
           title=f"{name} Wikipedia · OLMo-2 1B · {'complete' if complete else 'partial'} size curve")
    ax.legend(loc='best', fontsize=9)
    fig.supxlabel(f'20231101.{lang} · 12–48-token windows · k=50 · seed 0 · bf16\n'
                  'Nested submatrices of one 10K draw; sampling uncertainty not estimated. Dotted line: n=2500.',
                  fontsize=9)
    suffix = 'english' if lang == 'en' else lang  # keep the existing English file name
    destination = ROOT / f'report/figures/main/fig_wikipedia_{suffix}_scaling.png'
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    print(f'{len(results)}/{len(config["sizes"])} spectra; wrote {destination}')


def compare(langs):
    names = yaml.safe_load((ROOT / 'configs/languages.yaml').read_text())
    fig, ax = plt.subplots(figsize=(10, 4.8), layout='constrained')
    for lang in langs:
        table = pd.read_csv(ROOT / f'results/wikipedia_scaling/olmo2-1b/{lang}/alpha_scaling.csv').sort_values('n_hist')
        ax.plot(table.n_hist, table.alpha, 'o-', color=COLORS[lang], markersize=4,
                label=f"{names[lang]['name']} ({lang}; n={int(table.n_hist.iloc[-1]):,}: {table.alpha.iloc[-1]:.3f})")
    ax.axhline(.5, color='#777777', lw=1, linestyle='--', label='α = 0.5')
    ax.set(xscale='log', xlabel='n histories = n futures (log scale)', ylabel='Fitted raw α',
           title='Wikipedia · OLMo-2 1B · raw α versus matrix size')
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    ax.title.set_size(15)
    ax.legend(loc='best', fontsize=11)
    fig.supxlabel('20231101 dumps · 12–48-token windows · k=50 · seed 0 · bf16\n'
                  'Nested submatrices of one 10K draw per language; sampling uncertainty not estimated.', fontsize=9)
    destination = ROOT / 'report/figures/main/fig_wikipedia_scaling_by_language.png'
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    print(f'wrote {destination}')


if __name__ == '__main__':
    main()
