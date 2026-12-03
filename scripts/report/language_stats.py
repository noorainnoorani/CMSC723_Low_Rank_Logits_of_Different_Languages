"""Are the cross-language differences in alpha larger than sampling-seed noise?

Each seed draws a new set of Wikipedia histories and futures for one language and refits alpha,
with the model, tokenizer, matrix size and fit fixed. The seed-to-seed spread is therefore the
sampling variability of alpha; it says nothing about variation across models or tokenizers.

Questions, one section each in the output:
  1. Do the languages differ at all?              Kruskal-Wallis test across languages
  2. Which pairs of languages differ?             Welch t-test per pair, Holm-corrected
  3. Is the language ranking the same elsewhere?  Spearman rho between datasets, seed-bootstrap CI
  4. Is alpha above 0.5?                          per-language mean with a 95% t interval

Run from the repository root:
    python3 scripts/report/language_stats.py
Writes results/tables/language_stats.md and one results/tables/language_pairs_<dataset>.csv per dataset.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"

SEEDS_DIR = ROOT / "results" / "seed_variability"
# name -> CSV files with columns lang, seed, alpha (all: token window 12-48, bf16, k=50).
DATASETS = {
    "OLMo-2 1B, n=300": ["token_window_alpha_100seeds.csv", "token_window_alpha_100seeds_extra.csv"],
    "OLMo-2 7B, n=300": ["token_window_alpha_7b_10seeds.csv", "token_window_alpha_7b_10seeds_extra.csv"],
    "OLMo-2 1B, n=2000": ["token_window_alpha_n2000.csv"],
}
RANKING_PAIRS = [("OLMo-2 1B, n=300", "OLMo-2 7B, n=300"),
                 ("OLMo-2 1B, n=300", "OLMo-2 1B, n=2000")]
# n=2000 has ten seeds for 20 languages; comparisons use only shared languages.
# am, lo and zu remain in n=300 and have no n=2000 estimates.
LEVEL = 0.05          # family-wise error rate for the pairwise tests
BOOTSTRAP = 2000      # resamples for the ranking-stability interval
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- data

def load(files):
    paths = [SEEDS_DIR / f for f in files]
    if not all(p.exists() for p in paths):
        return None
    d = pd.concat([pd.read_csv(p)[["lang", "seed", "alpha"]] for p in paths], ignore_index=True)
    if d[["lang", "seed"]].isna().any().any() or d.duplicated(["lang", "seed"]).any():
        raise ValueError(f"Missing or duplicate language/seed identifiers in {files}")
    if not np.isfinite(d.alpha.to_numpy()).all():
        raise ValueError(f"Non-finite alpha in {files}")
    if (d.groupby("lang").size() < 5).any():
        raise ValueError(f"At least five seeds per language are required: {files}")
    return d


def by_language(d):
    """{language: array of per-seed alpha}, ordered from lowest to highest mean."""
    groups = {lang: g.alpha.to_numpy() for lang, g in d.groupby("lang")}
    return dict(sorted(groups.items(), key=lambda item: item[1].mean()))


# ---------------------------------------------------------------- statistics

def holm(p):
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.maximum.accumulate((m - np.arange(m)) * p[order]).clip(max=1)
    out = np.empty(m)
    out[order] = adjusted
    return out


def mean_ci(x):
    """Mean and 95% t interval."""
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - half, x.mean() + half


def kruskal_wallis(groups):
    """H statistic, p-value, and epsilon^2 = share of rank variance explained by language (0 to 1)."""
    h, p = stats.kruskal(*groups.values())
    n, k = sum(len(x) for x in groups.values()), len(groups)
    return h, p, (h - k + 1) / (n - k)


def pairwise(groups):
    """One row per language pair: mean difference b - a, 95% Welch CI, Welch p, Holm-adjusted p."""
    rows = []
    for a, b in combinations(groups, 2):
        test = stats.ttest_ind(groups[b], groups[a], equal_var=False)
        ci = test.confidence_interval(0.95)
        rows.append(dict(lang_a=a, lang_b=b, diff=groups[b].mean() - groups[a].mean(),
                         ci_low=ci.low, ci_high=ci.high, p=test.pvalue,
                         p_mwu=stats.mannwhitneyu(groups[b], groups[a],
                                                 alternative="two-sided", method="asymptotic").pvalue))
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p)
    table["significant"] = table.p_holm < LEVEL
    table["p_mwu_holm"] = holm(table.p_mwu)
    table["significant_mwu"] = table.p_mwu_holm < LEVEL
    return table


def ranking_agreement(x, y):
    """Spearman rho between the language means of two datasets, with a seed-bootstrap 95% interval."""
    langs = sorted(set(x) & set(y))
    rho = stats.spearmanr([x[l].mean() for l in langs], [y[l].mean() for l in langs]).statistic

    def resampled_means(groups):
        return [RNG.choice(groups[l], len(groups[l])).mean() for l in langs]

    boot = [stats.spearmanr(resampled_means(x), resampled_means(y)).statistic for _ in range(BOOTSTRAP)]
    return len(langs), rho, *np.percentile(boot, [2.5, 97.5])


# ---------------------------------------------------------------- report

def fmt_p(p):
    if p == 0:
        return "< 1e-300"  # below double precision
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def section_overall(data):
    lines = ["## 1. Do the languages differ at all?", "",
             "Kruskal-Wallis test across languages. ε² is the share of rank variance explained by language. "
             "The last two columns compare the typical seed-to-seed spread with the spread of the language means.", "",
             "| dataset | languages | seeds per language | H | p | ε² | median seed SD | SD of language means |",
             "|---|---|---|---|---|---|---|---|"]
    for name, groups in data.items():
        h, p, eps2 = kruskal_wallis(groups)
        counts = sorted({len(x) for x in groups.values()})
        seeds = str(counts[0]) if len(counts) == 1 else f"{counts[0]}–{counts[-1]}"
        seed_sd = np.median([x.std(ddof=1) for x in groups.values()])
        means_sd = np.std([x.mean() for x in groups.values()], ddof=1)
        lines.append(f"| {name} | {len(groups)} | {seeds} | {h:.0f} | {fmt_p(p)} | {eps2:.2f} | "
                     f"{seed_sd:.3f} | {means_sd:.3f} |")
    return lines


def section_pairs(data):
    lines = ["## 2. Which pairs of languages differ?", "",
             f"Welch t-test for every pair, Holm-corrected over all pairs within a dataset (family-wise α = {LEVEL}). "
             "The full tables are in `results/tables/language_pairs_<dataset>.csv`. "
             "Confidence intervals are pointwise, not simultaneous; significance uses adjusted p-values. "
             "Below, languages are sorted by mean α and each row compares adjacent means. "
             "Non-significance does not establish equivalence. "
             "Mann–Whitney U (two-sided, asymptotic with tie and continuity corrections), separately "
             "Holm-corrected, checks distributional differences as a sensitivity analysis; it is not a test of equal means.", ""]
    for name, groups in data.items():
        table = pairwise(groups)
        slug = name.lower().replace("olmo-2 ", "").replace(", n=", "_n").replace(" ", "")
        table.to_csv(TABLES / f"language_pairs_{slug}.csv", index=False, float_format="%.6g")
        means = {l: x.mean() for l, x in groups.items()}
        lines += [f"### {name}", "",
                  f"{table.significant.sum()} of {len(table)} pairs differ after correction. "
                  f"Mann–Whitney sensitivity: {table.significant_mwu.sum()}/{len(table)}; "
                  f"both tests: {(table.significant & table.significant_mwu).sum()}/{len(table)}.", "",
                  "| lower | higher | mean α (lower → higher) | difference [95% CI] | Holm p | differ? |",
                  "|---|---|---|---|---|---|"]
        order = list(groups)
        indexed = table.set_index(["lang_a", "lang_b"])
        for a, b in zip(order, order[1:]):
            r = indexed.loc[(a, b)]
            lines.append(f"| {a} | {b} | {means[a]:.3f} → {means[b]:.3f} | "
                         f"{r['diff']:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {fmt_p(r.p_holm)} | "
                         f"{'yes' if r.significant else 'no'} |")
        lines.append("")
    return lines


def section_ranking(data):
    lines = ["## 3. Is the language ranking the same in another setting?", "",
             "Spearman ρ between the language means of two datasets, over their shared languages. "
             f"The interval resamples seeds within each language ({BOOTSTRAP} bootstrap draws), "
             "so it reflects sampling noise only.", "",
             "| datasets | shared languages | Spearman ρ | 95% interval |", "|---|---|---|---|"]
    for x, y in RANKING_PAIRS:
        if x in data and y in data:
            n, rho, low, high = ranking_agreement(data[x], data[y])
            lines.append(f"| {x} vs {y} | {n} | {rho:+.2f} | [{low:+.2f}, {high:+.2f}] |")
    return lines


def section_half(data):
    lines = ["## 4. Is α above 0.5?", "",
             "Mean α with a 95% t interval over seeds. *above* / *below*: the whole interval is on that side of 0.5.", ""]
    for name, groups in data.items():
        lines += [f"### {name}", "", "| language | seeds | mean α [95% CI] | seeds above 0.5 | verdict |",
                  "|---|---|---|---|---|"]
        for lang, x in groups.items():
            mean, low, high = mean_ci(x)
            verdict = "above" if low > 0.5 else "below" if high < 0.5 else "unclear"
            lines.append(f"| {lang} | {len(x)} | {mean:.3f} [{low:.3f}, {high:.3f}] | "
                         f"{(x > 0.5).sum()}/{len(x)} | {verdict} |")
        lines.append("")
    return lines


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    data = {}
    for name, files in DATASETS.items():
        d = load(files)
        if d is None:
            print(f"skip {name}: {files} not found")
            continue
        data[name] = by_language(d)

    lines = ["# Statistical tests of cross-language differences in α", "",
             "Generated by `scripts/report/language_stats.py`; do not edit by hand.", "",
             "**Scope.** Seeds resample histories and futures only; the model, tokenizer, matrix size and fit are fixed. "
             "Significance here means a difference is larger than sampling noise for this model and n; "
             "it does not show that the difference generalizes to other models or to larger n. "
             "Here n denotes histories and futures per matrix, not the number of independent observations: "
             "each fitted seed-level α is one observation. The current alpha column is used, never alpha_legacy. "
             "Cross-language tests treat separately sampled language corpora as independent; identical seed "
             "numbers do not identify translated or paired texts. Results are conditional on the fixed cached corpora. "
             "Article reuse and a shared random-number stream can limit an independence interpretation; "
             "these tests do not quantify uncertainty over new corpora or training initializations.", ""]
    lines += section_overall(data) + [""] + section_pairs(data) + section_ranking(data) + [""] + section_half(data)
    out = TABLES / "language_stats.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
