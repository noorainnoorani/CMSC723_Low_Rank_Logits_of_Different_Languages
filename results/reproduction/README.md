# Partial reproduction of the original paper

This is a separate English wiki experiment, not part of the 168-matrix multilingual grid. The completed run uses `allenai/OLMo-2-0425-1B` (revision commit `a1847dff35000b4271fa70afc5db10fd29fedbdf`) and the wiki split of `allenai/olmo-mix-1124`, sampled from its first two files with seed 0. It has 10,000 histories, 9,929 nonempty futures, and 50 tokens per future; 71 empty futures were excluded. The forward pass used bfloat16. The locally cached `samples.json` is gitignored; `olmo1b/run.json` records the sample hash and run metadata.

![Singular values and rank approximation errors](../figures/reproduction_olmo1b.png)

| Matrix | Shape | Paper-style α | Repository α |
| --- | --- | ---: | ---: |
| Full | 10,000 × 496,450 | 0.5265 | 0.5681 |
| 2× fewer entries | 7,071 × 351,000 | 0.5196 | 0.5635 |
| 4× fewer entries | 5,000 × 248,200 | 0.5115 | 0.5580 |
| 8× fewer entries | 3,535 × 175,500 | 0.5018 | 0.5510 |
| 16× fewer entries | 2,500 × 124,100 | 0.4917 | 0.5437 |

The original paper reports α ≈ 0.561 for OLMo-1B ([Figure 6](https://arxiv.org/html/2510.24966v1)). The paper-style fit drops the largest singular value and renumbers the rest from 1; the existing repository fit uses different indexing and endpoint handling. The numbers therefore should not be compared as if they used the same fit. Our paper-style α is 0.0345 below the paper's reported value; the difference is not resolved by this run. Sampling, checkpoint and precision details may also differ; no uncertainty estimate or independent seed is available.

The plot's KL curves use the SVD approximation computed from the Gram eigenvectors and renormalize over the 50 retained candidates. On the full matrix, KL decreases from 0.251 nats at rank 10 to 0.084 at rank 500; the stored randomized `torch.svd_lowrank` values are 0.251 and 0.086 respectively. The same `analysis.json` contains both curves. Downsized matrices are nested leading submatrices, not independent replicates.

The step-0 run is in progress and has no completed analysis. Other models, paper figures, and downstream experiments are not yet reproduced. Sampling choices, including future rounding, are documented in `src/lrm/reproduction.py`; regenerate this plot with `python scripts/report/plot_reproduction.py` after the analysis completes.
