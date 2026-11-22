This is an interesting proposal, and I like the plan to validate in English before extending it to other languages! The proposed analyses provide sufficient scope for the project. A few comments:

1. Matching character counts may still produce different token-length distributions across languages, so I suggest checking whether the findings also have under token-matched sampling. Your proposed PolyMath experiment would also be useful for separating language differences from differences in task.
2. for the ablation, I suggest checking whether the cross-language findings hold across several values of k. The same k may cover different amounts of probability vary across languages.
3. Please clarify how you will estimate each language's resource level for each model. I used Wikipedia size before (https://arxiv.org/pdf/2503.01996) but you could use other criteria! Also, a small runtime pilot would help determine the experimental scope. Evaluating all history–future combinations can be expensive even when the model itself fits in memory.

If you have any questions, feel free to stop by during office hours!

-Yekyung