"""Audit excluding am, lo and zu without changing any input data or primary estimates.

Run from the repository root with .venv/bin/python. Correlation p-values are
exploratory and unadjusted; language-pair tests retain the existing Holm procedure.
Writes results/tables/language_subset_sensitivity.csv.
"""
import pandas as pd
from scipy.stats import spearmanr

from language_stats import DATASETS, SEEDS_DIR, TABLES, by_language, kruskal_wallis, load, pairwise

EXCLUDED = {"am", "lo", "zu"}


def main():
    rows = []

    def record(analysis, statistic, full, reduced, n_full, n_reduced, p_full=None, p_reduced=None):
        rows.append(dict(analysis=analysis, statistic=statistic, n_full=n_full,
                         n_without_am_lo_zu=n_reduced, value_full=full,
                         value_without_am_lo_zu=reduced, p_full=p_full,
                         p_without_am_lo_zu=p_reduced))

    tokenization = pd.read_csv(TABLES / "tokenization.csv").set_index("lang")
    assert len(tokenization) == 23 and EXCLUDED <= set(tokenization.index)
    for label, extra_excluded in [("all", set()), ("without en", {"en"}),
                                  ("without European five", {"en", "fr", "de", "es", "ru"})]:
        full = tokenization.drop(index=list(extra_excluded))
        reduced = full.drop(index=list(EXCLUDED))
        for y in ["step0_median", "trained_median", "gain_median"]:
            for x in ["effective_token_types", "byte_fragment_share", "tokens_per_char",
                      "gzip_ratio", "cc_share_pct", "wiki_articles"]:
                a, b = spearmanr(full[x], full[y]), spearmanr(reduced[x], reduced[y])
                record(f"tokenization/{label}/{y}/{x}", "Spearman rho",
                       a.statistic, b.statistic, len(full), len(reduced), a.pvalue, b.pvalue)

    datasets = {}
    for name, files in DATASETS.items():
        data = load(files)
        assert data is not None and not data.duplicated(["lang", "seed"]).any()
        full = by_language(data)
        reduced = by_language(data[~data.lang.isin(EXCLUDED)])
        datasets[name] = data
        h_a, p_a, eps_a = kruskal_wallis(full)
        h_b, p_b, eps_b = kruskal_wallis(reduced)
        record(name, "Kruskal-Wallis H", h_a, h_b, len(full), len(reduced), p_a, p_b)
        record(name, "Kruskal-Wallis epsilon squared", eps_a, eps_b, len(full), len(reduced))
        a, b = pairwise(full), pairwise(reduced)
        for table in [a, b]:
            table["pair"] = [tuple(sorted((x, y))) for x, y in zip(table.lang_a, table.lang_b)]
        common = a.merge(b, on="pair", suffixes=("_full", "_reduced"))
        record(name, "significant common language pairs (Holm)",
               common.significant_full.sum(), common.significant_reduced.sum(), len(common), len(common))
        record(name, "Holm decisions changed on common pairs", 0,
               (common.significant_full != common.significant_reduced).sum(), len(common), len(common))

    datasets["Qwen3-0.6B, n=300"] = pd.read_csv(SEEDS_DIR / "qwen3-0.6b_token_window_alpha_10seeds.csv")
    datasets["OLMo-2 1B, character n=300"] = pd.read_csv(SEEDS_DIR / "char_alpha_10seeds.csv")
    reference = datasets["OLMo-2 1B, n=300"]
    for name, other in datasets.items():
        if name == "OLMo-2 1B, n=300":
            continue
        for estimator in ["mean", "median"]:
            # Means use all stored seeds, like language_stats.py; control medians
            # use seeds 0–9 at each condition, like fig_supp_controls.py.
            x = reference if estimator == "mean" else reference[reference.seed < 10]
            y = other if estimator == "mean" else other[other.seed < 10]
            joined = pd.concat([x.groupby("lang").alpha.agg(estimator),
                                y.groupby("lang").alpha.agg(estimator)], axis=1).dropna()
            reduced = joined.drop(index=list(EXCLUDED), errors="ignore")
            a, b = spearmanr(joined.iloc[:, 0], joined.iloc[:, 1]), spearmanr(reduced.iloc[:, 0], reduced.iloc[:, 1])
            record(f"ranking/1B n300 vs {name}/{estimator}", "Spearman rho",
                   a.statistic, b.statistic, len(joined), len(reduced), a.pvalue, b.pvalue)

    for label, frame in [("full", tokenization),
                         ("without", tokenization.drop(index=list(EXCLUDED)))]:
        # Same groups as Result 3b/3c: 14–26 effective types versus 57+.
        high = frame[frame.effective_token_types < 40]
        low = frame[frame.effective_token_types >= 40]
        assert high.step0_min.min() > low.step0_max.max(), label
        assert high.gain_median.max() < low.gain_median.min(), label
        print(f"{label}: {len(high)} byte-split scripts / {len(low)} others; "
              f"step-0 separation and training-gain separation both retained")

    out = TABLES / "language_subset_sensitivity.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.10g")
    print(out)


if __name__ == "__main__":
    main()
