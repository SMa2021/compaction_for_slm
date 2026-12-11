# MISeD ICL: IS1005a and ES2012d

Complete: **True**. Predictions 6084/6084; NLL records 6552/6552.

All readers use the same revised prompt, full gold preceding discussion, greedy decoding and a 512-token answer cap. F1 is word overlap; NLL is answer-token mean negative log likelihood, excluding prompt and EOS. Lower NLL is better. Agent review is recorded separately in [api-review/report.md](api-review/report.md) and is not yet complete.

| Condition | Answers | F1 (%) | Reference NLL | Verified NLL (4 wordings) |
| --- | ---: | ---: | ---: | ---: |
| zero_shot_matched | 468 | 27.0518 | 1.7258 | 2.1254 |
| Q_Q_stronger_first | 468 | 26.5723 | 1.7515 | 2.1982 |
| Q_Q_bad_first | 468 | 27.4099 | 1.7359 | 2.3920 |
| T_T_stronger_first | 468 | 27.0416 | 1.7289 | 2.0841 |
| T_T_bad_first | 468 | 27.3962 | 1.7503 | 2.2611 |
| Q_T_stronger_first | 468 | 26.7506 | 1.7467 | 2.3739 |
| Q_T_bad_first | 468 | 26.8732 | 1.7617 | 2.1766 |
| T_Q_stronger_first | 468 | 26.9819 | 1.7351 | 2.3848 |
| T_Q_bad_first | 468 | 27.4489 | 1.7313 | 2.2005 |
| QT_QT_stronger_first | 468 | 26.7822 | 1.7227 | 2.1511 |
| QT_QT_bad_first | 468 | 27.6831 | 1.7402 | 2.3910 |
| full | 468 | 29.8049 | 1.4076 | 1.9716 |
| cached_original_B | 468 | 27.0075 | 1.7101 | 2.2461 |

Q = existing Qwen draft with critique; T = teacher summary with feedback; QT = both versions, source included once. Stronger/bad names describe the chosen meetings, not guaranteed summary correctness. Full is the source-transcript reader; cached_original_B uses the previous zero-shot memory with this run’s reader prompt.

Exploratory previously inspected train-pilot meetings; not validation/test.
IS1005a is relatively stronger, not an established clean positive.
Reference NLL is wording-sensitive; verified targets are a selected diagnostic subset.
Gold preceding dialogue retained identically in all reader conditions.
2048-token retained summaries; natural over-budget output is recorded before clipping.
OpenAI API review is deferred; no agent correctness metric is computed here.
