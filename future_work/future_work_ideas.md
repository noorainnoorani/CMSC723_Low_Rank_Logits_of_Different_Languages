Future work ideas we can do:

- Run a more rigorous benchmark study to test whether there is a real performance difference between languages, using the same workloads, hardware, and measurement methodology across implementations.
- Measure each language against a clear baseline and isolate variables such as compiler/runtime version, input size, warm-up time, memory pressure, and CPU affinity to avoid misleading comparisons.
- Recreate the original paper’s experiments as closely as possible and compare our results directly to the reported baseline values, including checking whether the underlying benchmark code or data can be recovered for replication.
- If the original paper’s numbers are unavailable, reconstruct the benchmark setup from available artifacts, documentation, or prior publications and document any differences in environment or assumptions.
- Add automated benchmarking scripts and reproducible test harnesses so results can be rerun consistently and compared across versions of the code and language runtimes.
- Validate whether observed speed differences are statistically meaningful by running multiple trials, reporting variance, confidence intervals, and median/mean performance rather than single-run numbers.
- Document the exact benchmark setup and caveats in the project so readers can judge whether the comparison is fair and whether the results generalize beyond the tested scenarios.
