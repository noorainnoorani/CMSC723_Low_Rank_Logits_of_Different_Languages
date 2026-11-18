# Scripts

- `prepare.py`, `build_matrix.py`, `run_matrices.py`, and `run_scale.py`: prepare inputs and build matrices.
- `measure/` and `run_measurements.sh`: auxiliary measurements.
- `report/` and `make_report.sh`: produce report tables and figures.
- `report/common_crawl_linear.py`: generate linear-axis versions of the slide Common Crawl comparisons from saved CSV tables; Result 5 includes raw and history-centered α. The original log-axis figures remain available.
- `sync_hpc.sh`: synchronize the project with HPC nodes.
- `start_wikipedia_scaling.sh`, `run_wikipedia_scaling.py`, and `wikipedia_scaling_status.py`: build one English Wikipedia 10K matrix using shared row blocks on GPU 0–3, then fit α on 29 nested sizes. See [the run notes](../results/wikipedia_scaling/README.md).
- `sync_wikipedia_scaling.sh [--watch]`: fetch scaling summaries and redraw the local α figure; watch mode follows the run through completion.
- `start_reproduction_scaling.sh [threads]` and `run_reproduction_scaling.py`: reanalyze saved OLMo-mix OLMo-2 1B blocks on HPC CPUs for the same 29 history counts, without new inference. `sync_reproduction_scaling.sh [--watch]` retrieves results and redraws the reproduction and research comparison. See [run notes](../results/reproduction_scaling/README.md).
- `report/fig_training_delta_cc.py`: plot Common Crawl share versus trained-minus-step-0 α from the saved tables.

See the [root README](../README.md) for commands and prerequisites.
