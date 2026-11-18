"""Plot trained-minus-step-0 alpha against Common Crawl share from saved tables.

Run from the repository root: .venv/bin/python scripts/report/fig_training_delta_cc.py
The n=300 panel uses the difference of the two five-seed medians; n=2000
pairs the two checkpoint rows on language and seed within each protocol.
"""
import pandas as pd
from scipy.stats import spearmanr
from lrm.config import MAIN_FIGS, TABLES
from lrm.style import plt


def panel(ax, data, metric, title):
    rho, p = spearmanr(data.cc_share_pct, data[metric])
    ax.scatter(data.cc_share_pct, data[metric], s=30, color='#4a6fa5', zorder=3)
    for _, row in data.iterrows():
        ax.annotate(row.lang, (row.cc_share_pct, row[metric]), xytext=(3, 3),
                    textcoords='offset points', fontsize=7)
    ax.axhline(0, color='#888888', lw=.7)
    ax.set_xscale('log')
    ax.set_xlabel('Common Crawl language share (%) · log scale')
    ax.set_ylabel('Δα (trained − step 0)')
    ax.set_title(f'{title}\nSpearman ρ = {rho:+.2f}, p = {p:.3f}', fontsize=10)
    print(f'{title}: n={len(data)}, rho={rho:.3f}, p={p:.3f}, delta range={data[metric].min():.3f}–{data[metric].max():.3f}')


def main():
    MAIN_FIGS.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(TABLES / 'tokenization.csv')
    assert len(d) == 23 and (d.step0_count == 5).all() and (d.trained_count == 5).all()
    assert (d.cc_share_pct > 0).all()
    d['delta'] = d.trained_median - d.step0_median
    fig, ax = plt.subplots(figsize=(8, 4.6))
    panel(ax, d, 'delta', 'Token window · n=300 · five-seed checkpoint medians')
    fig.tight_layout()
    fig.savefig(MAIN_FIGS / 'fig_training_delta_cc_n300.png', dpi=180)
    plt.close(fig)

    summary = pd.read_csv(TABLES / 'summary.csv')
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for col, protocol in enumerate(['token window', 'char (paper)']):
        trained = summary[(summary.protocol == protocol) & (summary.model == 'olmo2-1b') & (summary.n == 2000) & (summary.seed == 0)]
        step0 = summary[(summary.protocol == protocol + ' · untrained') & (summary.model == 'olmo2-1b@stage1-step0-tokens0B') & (summary.n == 2000) & (summary.seed == 0)]
        paired = trained.merge(step0, on=['lang', 'n', 'seed'], suffixes=('_trained', '_step0'), validate='one_to_one')
        assert len(paired) == 6 and (paired.cc_share_pct_trained == paired.cc_share_pct_step0).all()
        paired['cc_share_pct'] = paired.cc_share_pct_trained
        assert (paired.cc_share_pct > 0).all()
        for row, metric in enumerate(['alpha', 'alpha_centered']):
            paired['delta'] = paired[metric + '_trained'] - paired[metric + '_step0']
            panel(axes[row, col], paired, 'delta', f'{protocol} · {"raw" if row == 0 else "history-centered"} α')
    fig.suptitle('OLMo-2 1B · n=2000 · seed 0 · six languages', fontsize=12)
    fig.tight_layout()
    fig.savefig(MAIN_FIGS / 'fig_training_delta_cc_n2000.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
