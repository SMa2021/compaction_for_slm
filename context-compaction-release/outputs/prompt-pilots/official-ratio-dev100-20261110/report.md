# Official Qwen prompt and 40% memory target: 100 MuSiQue development examples

The official prompt is unchanged at the pinned Qwen Code revision. Ratio-40 appends only a source-relative token-length instruction. Both use the same 4B NF4/BF16, greedy, native-thinking-off configuration and 20,000-token generation ceiling. Prompt-requested analysis counts toward cost and is removed before answering. This is the official prompt in our harness, not a full Qwen Code run.

No 350-word instruction or 1,024-token memory ceiling is used. Target ratio means retained/source tokens: 40% retained, approximately 60% removed. Ratio-soft retains the actual completed memory; ratio-hard prefix-clips that same generation to its per-example target. XML markup counts toward memory. Capped or unclosed outputs yield empty memory and remain in every denominator.

| Condition | EM % | F1 % | Mean memory tokens | Retained/source % | Total model tokens | Generated compactor tokens | Cap % | Missing memory % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| official | 8.00 | 13.93 | 609.1 | 24.29 | 5195.6 | 1234.7 | 0.00 | 6.00 |
| ratio40_soft | 8.00 | 10.12 | 569.2 | 22.70 | 5709.6 | 1713.0 | 3.00 | 7.00 |
| ratio40_hard | 8.00 | 9.62 | 562.0 | 22.41 | 5702.3 | 1713.0 | 3.00 | 7.00 |

Ratio target compliance: 86.00% of all 100 cases produce an accepted final memory within target; 93/100 have an accepted final memory. Hard clipping occurs on 7.00% of cases. Empty failed memories are not counted as successful budget adherence. The strict condition may cut XML mid-field.

official: 6/100 outputs leave an analysis block unclosed; 6/100 contain a closed snapshot in the raw output but lose it under the pinned app's rule that removes an unclosed analysis block through end of output. This is a formatting/postprocessing failure, distinct from hitting the generation ceiling.

ratio40: 5/100 outputs leave an analysis block unclosed; 4/100 contain a closed snapshot in the raw output but lose it under the pinned app's rule that removes an unclosed analysis block through end of output. This is a formatting/postprocessing failure, distinct from hitting the generation ceiling.

Capped generations are listed with repeated-eight-word-span diagnostics in analysis.json. That lexical measure distinguishes obvious repetition from a useful long output; it is not semantic fidelity recall.

## Saved controls on these exact 100 IDs

| Condition | EM % | F1 % | Mean memory tokens | Total model tokens |
| --- | ---: | ---: | ---: | ---: |
| full | 39.00 | 46.18 | 2507.9 | 2596.8 |
| truncate | 13.00 | 16.85 | 1024.0 | 1110.5 |
| bm25 | 25.00 | 32.98 | 1000.8 | 1089.1 |
| summary | 14.00 | 19.80 | 1021.9 | 4700.1 |
| bounded_350_words | 21.00 | 27.55 | 672.0 | 4056.1 |

Full context has no compactor. BM25 uses the question, while both new compressors are query-blind within a question-specific passage bundle. These controls are reused, with no new generation cost.

ratio_soft_minus_official: F1 -3.81 points (paired 95% interval -10.34 to +2.75); EM gains/losses 5/5.

ratio_hard_minus_ratio_soft: F1 -0.50 points (paired 95% interval -1.50 to +0.00); EM gains/losses 0/0.

official_minus_original_summary: F1 -5.87 points (paired 95% interval -14.45 to +2.28); EM gains/losses 4/10.

ratio_hard_minus_original_summary: F1 -10.18 points (paired 95% interval -17.82 to -2.86); EM gains/losses 5/11.

Total model-token costs include compactor inputs, drafting analysis, final outputs and reader inputs/outputs. The two ratio readouts share one generation; their per-method costs are hypothetical standalone costs. Tracked actual run cost is 1,096,267 model tokens, excluding warmup. Generation seconds and GPU memory are in analysis.json; timings can include first-use shape compilation.

This is a small, exploratory development pilot nested in earlier runs. It does not identify an optimal ratio, isolate model size, or measure Qwen-recommended sampling. No failures are dropped from accuracy. The coding/conversation schema may be a poor fit for passage compaction; that mismatch is intentional in this test.

[Exact protocol](../../docs/official-ratio-pilot-2026-11-10.md). [Examples with original passages](../../artifacts/official-ratio-dev100-20261110/review/README.md).

Prediction SHA-256: `c9cdf57166a22d97a4802a4b956824efad050e0420b80899e1707598a395369f`.
