"""Build results/tables/report_table.csv from the saved runs and draw the main report figures.

Needs the raw matrices (*.npy) and results/tables/subsample.csv (scripts/report/subsample_ci.py).
"""
import numpy as np
import pandas as pd
from lrm import figures
from lrm.analysis import effective_rank, fit_power_law, normalized_sv
from lrm.config import MAIN_FIGS, TABLES
from lrm.runs import load_runs

sub_sd = pd.read_csv(TABLES / "subsample.csv").groupby(["protocol", "model", "lang", "seed"]).alpha.std(ddof=0)

rows = []
for m, npy in load_runs():
    M = np.load(npy)
    rows.append(dict(protocol=m["protocol"], model=m["base_model"], lang=m["lang"], seed=m["seed"],
                     token_matched_to=m.get("token_matched_to"), alpha=fit_power_law(normalized_sv(M))[0],
                     alpha_sub_sd=sub_sd[(m["protocol"], m["model"], m["lang"], m["seed"])],
                     eff_rank_centered=effective_rank(normalized_sv(M - M.mean(0))),
                     hist_tokens=float(np.mean(m["hist_tokens"]))))
table = pd.DataFrame(rows)
# Under the token-matched protocol the reference language keeps the paper's 50-200 char range, so its
# matrix is the char (paper) run; reuse that row instead of storing an identical matrix twice.
for model in figures.MODELS:
    tm = table[(table.model == model) & (table.protocol == "char, token-matched")]
    for ref in set(tm.token_matched_to.dropna()) - set(tm.lang):
        r = table[(table.model == model) & (table.protocol == "char (paper)") & (table.lang == ref) & (table.seed == 0)].copy()
        r["protocol"], r["token_matched_to"] = "char, token-matched", ref
        table = pd.concat([table, r], ignore_index=True)
table.to_csv(TABLES / "report_table.csv", index=False)

MAIN_FIGS.mkdir(parents=True, exist_ok=True)
for name, fig in [("fig1_alpha_by_protocol", figures.alpha_by_protocol(table)),
                  ("fig2_alpha_vs_competence", figures.alpha_vs_competence(table, figures.load_measurement("parallel_bits"))),
                  ("fig3_hidden_vs_logit", figures.hidden_vs_logit(table, figures.load_measurement("hidden_geometry")))]:
    fig.savefig(MAIN_FIGS / f"{name}.png", dpi=150)

pd.set_option("display.width", 220)
print(table.pivot_table(index=["model", "protocol", "seed"], columns="lang", values="alpha").round(3).to_string())
