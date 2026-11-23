"""Audit Result 3 associations using the committed 23-language table.

Run: python3 scripts/report/tokenization_sensitivity.py
No model inference. Subsets are descriptive sensitivity checks, not causal tests.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"


def main():
    data = pd.read_csv(TABLES / "tokenization.csv").set_index("lang", verify_integrity=True)
    # Named group in Result 3b: rounded shares 90–98%, not a new threshold fitted to alpha.
    fragmented = ["ka", "hy", "km", "lo", "my", "te", "si", "am"]
    subsets = {
        "all": data,
        "without ja/zh/ko": data.drop(["ja", "zh", "ko"]),
        "eight heavily fragmented scripts": data.loc[fragmented],
        "other fifteen languages": data.drop(fragmented),
    }
    rows = []
    for subset, frame in subsets.items():
        for predictor in ["byte_fragment_share", "effective_token_types"]:
            values = frame[[predictor, "step0_median"]].to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite values in {subset}")
            rho, p = spearmanr(values[:, 0], values[:, 1])
            rows.append(dict(subset=subset, n_languages=len(frame), predictor=predictor,
                             spearman=rho, p_unadjusted=p))
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "tokenization_sensitivity.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
