# English reproduction size scaling

This CPU-only follow-up reuses the saved **OLMo-2 1B OLMo-mix wiki reproduction**
matrix under `results/reproduction/olmo1b/blocks/`. It does not run model inference
or replace the original `analysis.json`. It is separate from the new
`wikimedia/wikipedia`, `20231101.en` draw in `results/wikipedia_scaling/`.

`olmo1b-ckpt0/` applies the same analysis to the untrained OLMo-2 1B step-0 checkpoint
(`results/reproduction/olmo1b-ckpt0/blocks/`, the same OLMo-mix wiki samples as `olmo1b`).
Its raw α rises from 0.175 at n=300 to 0.359 at n=10,000, against 0.412 and 0.526 for the trained model.

The same 29 history counts from 10 to 10,000 are requested for both curves.
Each reproduction point uses the first n histories and `min(n, 9929)` futures,
retaining the fixed 50 candidates per future. The final reproduction point is
therefore 10,000 by (9,929 times 50), while the research target has 10,000 futures.
Both raw and history-centered spectra use the current corrected fitting routines,
full float64 Gram eigendecomposition, and the saved bf16-inference logits.
The two experiments differ in corpus, window sampling, and prefix protocol;
the comparison does not isolate a corpus effect. Each has one sampling seed.

On HPC B, start or resume with eight CPU threads and reduced scheduling priority:

```bash
bash scripts/start_reproduction_scaling.sh 8
tail -f logs/reproduction_scaling/cpu.log
tmux -L cmsc723-reproduction-scaling attach -t reproduction-scaling
```

The tmux job continues after SSH or this chat disconnects. Completed sizes are
saved atomically as `olmo1b/n*.spectrum.json`; restarting skips those files after
checking input identity. Blocks are opened read-only and incomplete checkpoints
are rejected. A failure remains visible in the tmux pane and log. `done.json`
is written after all spectra and the remote plot complete.

From the local repository:

```bash
bash scripts/sync_reproduction_scaling.sh --watch
.venv/bin/python scripts/report/plot_reproduction_scaling.py
```

The watcher fetches small results every minute and redraws completed points only.
Its local tmux server is `cmsc723-reproduction-sync`, session `reproduction-sync`;
the log is `logs/reproduction_scaling/sync.log`. It exits after retrieving
`done.json`. Local sync needs the local machine running and connected; the HPC
computation continues independently. The separate Wikipedia watcher refreshes
the comparison as new research results arrive. Generated plots are
`report/figures/main/fig_reproduction_english_scaling.png` and
`report/figures/main/fig_english_scaling_comparison.png`.
The slides use `report/figures/main/fig_english_scaling_comparison_raw.png`,
which compares raw α only; history-centered diagnostics remain in the report.

Results arriving after a Git push remain local until the next explicit commit
and push. The watchers do not change Git branches or publish results.
