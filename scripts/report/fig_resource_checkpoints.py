"""Compare Common Crawl share with step-0, trained, and delta alpha.

Run: .venv/bin/python scripts/report/fig_resource_checkpoints.py
Uses saved n=300 token-window five-seed checkpoint medians; no inference.
"""
import pandas as pd
from scipy.stats import spearmanr
from lrm.config import MAIN_FIGS, TABLES
from lrm.style import COLORS, plt


def main():
    data = pd.read_csv(TABLES / 'tokenization.csv')
    if data.lang.duplicated().any() or not (data.cc_share_pct > 0).all():
        raise ValueError('Expected unique languages and positive resource shares')
    if not ((data.step0_count == 5) & (data.trained_count == 5)).all():
        raise ValueError('Expected five seeds per checkpoint')
    data['delta_alpha'] = data.trained_median - data.step0_median
    panels = [('step0_median', 'Untrained (step 0)', 'α untrained'),
              ('trained_median', 'Trained', 'α trained'),
              ('delta_alpha', 'Training-associated change', 'Δα (trained − untrained)')]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    stats = []
    for ax, (metric, title, ylabel) in zip(axes, panels):
        rho, p = spearmanr(data.cc_share_pct, data[metric])
        stats.append(dict(metric=metric, languages=len(data), spearman_rho=rho,
                          p_unadjusted=p))
        for row in data.itertuples():
            value = getattr(row, metric)
            ax.scatter(row.cc_share_pct, value, color=COLORS[row.lang], s=26)
            ax.annotate(row.lang, (row.cc_share_pct, value), xytext=(4, 4),
                        textcoords='offset points', fontsize=8)
        ax.set_xscale('log')
        ax.set_xlabel('Common Crawl language share (%) · log scale')
        ax.set_ylabel(ylabel)
        ax.set_title(f'{title}\nSpearman ρ={rho:+.3f}, p={p:.3g}')
        ax.margins(x=.12, y=.18)
        if metric == 'delta_alpha':
            ax.axhline(0, color='gray', lw=.7)
    fig.suptitle('OLMo-2 1B · token windows · n=300 · 23 languages\n'
                 'Five-seed median at each checkpoint; Δα is the difference of medians', fontsize=12)
    fig.tight_layout()
    MAIN_FIGS.mkdir(parents=True, exist_ok=True)
    for extension in ['png', 'pdf']:
        fig.savefig(MAIN_FIGS / f'fig_resource_checkpoints_n300.{extension}', dpi=180)
    plt.close(fig)
    data[['lang', 'cc_share_pct', 'step0_median', 'trained_median', 'delta_alpha']].to_csv(
        TABLES / 'resource_checkpoints_n300.csv', index=False)
    result = pd.DataFrame(stats)
    result.to_csv(TABLES / 'resource_checkpoints_n300_stats.csv', index=False)
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
