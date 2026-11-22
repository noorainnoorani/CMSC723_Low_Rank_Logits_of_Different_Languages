# Verification

`test_verification.py` checks that the matrix pipeline computes what the report describes. It runs
on CPU in a few seconds: a tiny randomly initialised Llama (and a hand-computable `ToyLM`) stands in
for the real models, so no download or GPU is needed.

```bash
uv run python -m unittest verification/test_verification.py -v
```

| Test class | What is checked |
|---|---|
| `Task1MatrixConstruction` | A 2 × (3 × 2) matrix worked out by hand; the real KV-cache/padding code path against brute force; chunk size does not change the result |
| `Task2MeanCentering` | Centering is over the full vocabulary (not the top-k, not padded head rows); logit softcapping is applied before centering |
| `Task3TopK` | The k selected tokens come from the future alone, are independent of the histories, and are shared by every row |
| `Task4Sampling` | Character- and token-window length rules; histories and futures come from disjoint articles; seeded sampling; PolyMath splits are disjoint and parallel across languages |
| `Task5SVD` | Singular values of a hand example and against NumPy; the n × nk shape and future-major column layout, including downstream use |

Unit tests for the α fit and the experiment runners (checkpointing, HPC sync, scaling runs) are in `../tests/`
(`uv run python -m unittest discover -s tests`).
