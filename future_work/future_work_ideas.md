Future work ideas we can do:

1. Recreate the original paper’s experiments as closely as possible and compare our results directly to the reported baseline values, including checking whether the underlying benchmark code or data can be recovered for replication.. Can we recreate the power law listed in the paper.
    - If original paper is not reproducable with our resources, can we show the same performance with the languages on random sequences of tokens compared to the sequences that make sense. See paper for details.
2. Verify the code is doing what we think it is doing.
3. Run a more rigorous benchmark study to test whether there is a real performance difference between languages, using the same workloads, hardware, and measurement methodology across implementations.
4. Validate whether observed speed differences are statistically meaningful by running multiple trials, reporting variance, confidence intervals, and median/mean performance rather than single-run numbers.
5. Document the exact benchmark setup and caveats in the project so readers can judge whether the comparison is fair and whether the results generalize beyond the tested scenarios.
