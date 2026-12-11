# Question-withheld QA preparation: 100-example development pilot

The compressor is told it is reading passages to prepare for a later comprehension question. It never receives that question or annotations. The fixed reader receives the question only after notes are saved. Same 100 IDs, 4B NF4/BF16, greedy/non-thinking serving and 20,000-token generation ceiling as the official-prompt pilot. No word target, XML schema or explicit drafting request. Ratio target is at most 40% of each source token length. Natural/soft outputs are not clipped; hard uses the same ratio generation clipped to its budget. Capped or unfinished outputs give empty memory and remain in scores.

| Condition | EM % | F1 % | Memory tokens | Retained/source % | Total model tokens | Cap % | Missing % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| official | 8.00 | 13.93 | 609.1 | 24.29 | 5195.6 | 0.00 | 6.00 |
| ratio40_soft | 8.00 | 10.12 | 569.2 | 22.70 | 5709.6 | 3.00 | 7.00 |
| ratio40_hard | 8.00 | 9.62 | 562.0 | 22.41 | 5702.3 | 3.00 | 7.00 |
| qa_natural | 30.00 | 39.60 | 2150.9 | 85.77 | 8466.9 | 7.00 | 7.00 |
| qa_ratio_soft | 25.00 | 36.56 | 1899.0 | 75.72 | 7799.2 | 6.00 | 6.00 |
| qa_ratio_hard | 14.00 | 20.12 | 930.7 | 37.11 | 6830.5 | 6.00 | 6.00 |

QA natural minus official: F1 +25.67 pp (paired 95% interval +16.62 to +35.08); EM gains/losses 23/1.

QA ratio minus official ratio: F1 +26.43 pp (paired 95% interval +16.91 to +36.42); EM gains/losses 22/5.

QA ratio minus QA natural: F1 -3.04 pp (paired 95% interval -11.01 to +4.70); EM gains/losses 5/10.

Strict clipping minus QA ratio: F1 -16.44 pp (paired 95% interval -24.43 to -8.82); EM gains/losses 2/13.

QA ratio: 0/100 accepted notes are within target; 94/100 need clipping.

This changes the task framing, content instructions and output format together, so it cannot isolate framing alone. It remains exploratory development evaluation, not an untouched test. All compressor/reader inputs and outputs count toward tokens. Per-method ratio costs include the shared compactor as hypothetical standalone cost.

## Exact compressor system prompt

```text
You will answer a reading-comprehension question using the supplied passages. The question will be provided in a later step and is not available yet. Before receiving the question, compress the passages into factual notes that will replace the original passages when answering. Preserve information needed to connect facts across passages: entity identities and aliases, who did what, relationships and their direction, dates, locations, negation and essential qualifiers. Distribute attention across the supplied passages. Use only facts stated in them. Keep source disagreements explicit; do not invent missing links or guess the question. Output only the compressed passage notes, without a description of the session, a plan, a request for the question, or an answer.
```

Ratio suffix template:

```text


The passage text contains {source} Qwen tokenizer tokens. Target at most {budget} tokens for the complete notes (40% of the source tokens).
```

[Examples and source passages](../../artifacts/task-framed-dev100-20261110/review/README.md).
