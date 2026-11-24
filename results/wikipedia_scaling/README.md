# Wikipedia size scaling

This follow-up uses **`wikimedia/wikipedia`, `20231101.en`** (and `20231101.fr`, `20231101.zh` under
`olmo2-1b/fr/` and `olmo2-1b/zh/`, same settings), the same source and
token-window protocol as the multilingual experiments. It is separate from the
OLMo-mix wiki reproduction under `results/reproduction/`.

The trained OLMo-2 1B checkpoint is pinned to
`a1847dff35000b4271fa70afc5db10fd29fedbdf`. One seed-0 draw contains 10,000 histories
and 10,000 futures from disjoint articles. Windows use 12–48 tokens, the BOS/EOS
separator prefix, k=50, and bf16 forward passes; matrix storage is float32.
Smaller matrices are exact leading `n × (50n)` submatrices of this draw, rather
than independently sampled runs. They need not equal the older standalone samples.

The size grid has 29 values from 10 through 10,000, approximately eight per
decade, with n=300, 2000, 2500, and 5000 included. The plots show fitted **raw α vs n**,
with en, zh, and fr overlaid in the main comparison. History-centered fits remain
available in the spectrum files and CSVs as diagnostics. Each spectrum uses a full float64 Gram
eigendecomposition and the current corrected fit; no KL computation is needed.
This is one nested draw, without uncertainty across sampling seeds. The available
range cannot establish asymptotic convergence or extrapolation to other languages.

On HPC B, after verifying local weights under `data/scale_models/olmo2-1b`:

```bash
bash scripts/start_wikipedia_scaling.sh 0 1 2 3
.venv/bin/python scripts/wikipedia_scaling_status.py
tmux -L cmsc723-wikipedia-scaling attach -t wikipedia-scaling
```

Workers share 16-history row blocks using kernel-managed file locks. At each
stage (300, 1000, 2000, 5000, 10000), they claim the block with the most remaining
history/future pairs first. A larger stage extends previously computed rows;
the total inference remains 10,000² pairs, rather than the sum of n² over all
plotted sizes. Completed rows are flushed and fsynced before progress is published.
The maximum matrix occupies about 20 GB, with no separate matrix snapshot per n.

`olmo2-1b/en/config.json` records data/model provenance and the pool/sample hashes.
`samples.json` fixes the inputs, `topk.npz` fixes columns, `blocks/` holds raw
checkpoints, and `n*.spectrum.json` holds complete spectra and fits. `done.json`
means all requested spectra are finished. The final worker also generates
`alpha_scaling.csv` and `report/figures/main/fig_wikipedia_english_scaling.png`.
To plot an available subset before completion:

```bash
.venv/bin/python scripts/report/plot_wikipedia_scaling.py
```

To redraw the main comparison after generating each language's CSV:

```bash
.venv/bin/python scripts/report/plot_wikipedia_scaling.py --compare en zh fr
```

From the local repository, `bash scripts/sync_wikipedia_scaling.sh` retrieves
small metadata/spectrum files and redraws the local figure; raw arrays and sampled
text remain on HPC B. Add `--watch` to repeat every five minutes until all spectra
are complete. Its progress is independent of the inference workers.

The earlier `10–20 minute` estimate concerned reanalysis of an existing matrix
from a different corpus. It does not apply to this new 100-million-pair inference.

Raw numeric arrays are compressed NPZ in the node-c checkout. Readers accept
legacy NPY paths too. Active checkpoints use a writable temporary NPY and
compress it on close; progress and input signatures are unchanged.
