# Context-compaction baselines

**December 4 data update:** the new [passage-disjoint dev49 and protected training pool](docs/clean-dev49-20261204.md) are active. Future training must use the dataset referenced by `artifacts/full-compaction-20261125/active-data-split.json` on gpu-box. The 49 development questions contain 46 two-hop and 3 three-hop examples; all their passages are excluded from training regardless of support/distractor role. Historical results and launchers below retain their original inputs.

MuSiQue-Answerable evaluation and compaction experiments. The supplied [proposal](docs/project-proposal.md) is preserved verbatim. The current [independent compactor DPO pipeline](docs/compaction-dpo-independent.md) trains two memory-writing LoRAs using a frozen preference judge or frozen reference-answer NLL. Each writer samples its own candidate pair, with generate → label → train refreshes every eight sources. The judge uses a stronger DPO length term; the NLL arm prices length before choosing a preference. No saved-memory ceiling or separately trained reward model is used. Source-quality validation, reference-wording sensitivity and numerical repeatability remain open. TACO remains later work.

The [three-round training pilot](results/compaction-dpo-pilot-20261121-recovery4/final-report.md) completed November 22 and passed its independent artifact audit. On 16 exploratory dev sources, final PPL is 2.123 judge / 2.367 NLL versus 2.272 initially, with retained/source ratios 56.6% / 33.9% versus 27.0%. [Paired source review](results/compaction-dpo-summary-review-20261122/round3/review.md) finds mixed factual repairs and regressions, plus a persistent NLL repetition failure. No quality–compression improvement or held-out generalization is established; reserved sources remain unscored.

The user-approved [unchanged continuation through five rounds](results/compaction-dpo-pilot-20261122-rounds45/final-report.md) is complete and passed its final artifact audit. Each arm has 127 updates. Final PPL is 2.194 judge / 2.604 NLL, with mean memory/source token ratios 75.0% / 27.9%. Both final PPLs are worse than round three; judge note growth continued with the length coefficient fixed at 0.5.

The [independent-arm GPU smoke test](results/compaction-dpo-independent-smoke-20261123/report.md) passed, including process resume and a separate discarded judge update. The [two-round independent continuation](results/compaction-dpo-independent-20261123/final-report.md) completed and passed its final audit: judge length coefficient 5.0; NLL preference cost `mean answer NLL + memory/source token ratio` (initial untuned price 1.0), with no second NLL DPO length term. Round-seven PPL is 2.006 judge / 3.049 NLL, with memory/source ratios 71.0% / 18.0%. The new generated-answer evaluation gives judge-plus-R512 F1 50.0 → 54.2 → 62.5 across rounds five through seven on the same 16 exploratory dev questions; standalone judge-memory F1 is 62.9 → 41.7 → 50.0. Independent replay started afresh; the reserved split remains unscored.

The [new two-round continuation](results/compaction-dpo-branches-20261123/final-report.md) completed and passed its final audit. Judge round eight scores PPL 1.817 / F1 72.92 at 73.8% retained/source; round nine has the same F1 but worse PPL 1.911 and larger notes (76.9%). The price-0.1 NLL branch finishes at round eight with PPL 2.238 / F1 62.92 and 22.4% retained/source, but three of sixteen summaries fail. It branched from round six, preserving optimizer state and recomputing replay preferences. Results use the same 16 exploratory dev sources; reserved sources remain unscored. Review completion and source fidelity before further training.

The [no-headings inference ablation](results/nll-no-headings-20261124/README.md) removed all article-title lines and paragraph numbers from the final NLL writer input while preserving passage bodies and the original reader retrieval. Failures fall from three to one, but PPL worsens 2.238 → 3.081 and answer F1 falls 62.92 → 37.50 on the same 16 dev cases. Both Chopin failures complete; the Raiders case still caps. This is not a default input change or new training result.

The next NLL training run must include [intermediate-hop answer supervision](docs/nll-hop-supervision-next-run.md): average per-answer-token NLL over intermediary answers and the final original-question answer, keeping the writer question-blind. This records the user's requirement; completed scores remain final-answer-only. The selected judge round-eight LoRA completed [the same heading-free inference test](results/judge-no-headings-20261124/README.md): PPL 1.817 → 1.966, F1 72.92 → 66.67, no failures, and retained/source 73.8% → 82.3%. It is less answer-score sensitive than NLL on this panel, with substantially larger memories. [The paired cross-writer comparison](results/heading-generalization-20261124/README.md) includes results excluding Raiders and common-valid diagnostics.

## Current state

The [question-withheld QA pilot](results/task-framed-dev100-20261110/report.md) is complete on the same 100 examples. Natural-length notes reach 30.00 EM / 39.60 F1 but retain 85.77% of source tokens. The 40%-target notes reach 25.00 / 36.56 while actually retaining 75.72%; none of the 94 completed outputs meets the target. Enforcing the budget by prefix clipping gives 14.00 / 20.12. This improves substantially over the coding-oriented prompt, but does not establish effective compaction at 40%. The task framing, factual instructions and format change together.

The [100-example official-prompt/ratio pilot](results/official-ratio-dev100-20261110/report.md) is complete. Official-prompt EM/F1 is 8.00/13.93; the same prompt with a 40% retained/source token target scores 8.00/10.12, and a strictly clipped readout of that generation scores 8.00/9.62. It uses no 350-word instruction or 1,024-token memory ceiling. Official outputs have no cap hits but six cleanup failures; ratio outputs have three cap hits and seven missing memories overall. [Protocol](docs/official-ratio-pilot-2026-11-10.md) and [manual observations](docs/official-ratio-observations-2026-11-10.md) explain the coding-session framing and limitations.

The original 2,417-question development evaluation is complete. Experiment A is also complete on all 2,417 saved summaries; B and the 4B/9B reader controls are complete on 128 matched questions. [Measured reports](results/memory-experiments-20261110/report.md), [reader observations](docs/reader-instruction-observations-2026-11-10.md), and [verifier examples](docs/verifier-observations-2026-11-10.md) describe the results and limitations. The separate 32-question native-thinking pilot is complete, but its native compactor exhausts 4,096 tokens without a final memory on every case; this is a censored serving-configuration result, not a best-capability estimate.

The [plain bounded-summary control](results/memory-experiments-20261110/summary-baseline.md) is a length-control ablation: on the matched 128 questions, the cap rate falls from 97.66% to 10.16% and F1 rises from 18.67 to 25.60. The paired interval for that accuracy change includes zero. The 350-word target is an experimental heuristic, not an agreed default or model requirement. Future budgets need a stated cost/compression objective and multiple-budget comparisons. The original all-development result and A/B definitions remain preserved.

The two-step QLoRA check passed at actual lengths 1,594 and 2,041 tokens, with 6.50 GiB peak allocated memory. This establishes a short-sequence feasibility check, not a trained compactor or full-length training fit. [Prompt provenance and thinking settings](docs/compaction-prompts-and-thinking-2026-11-10.md) include the exact original prompt and primary-source research. The November 4 [setup status](docs/setup-status.md) is historical.

## Model choice, checked November 4, 2026

Use [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B), a post-trained checkpoint with a 4B text backbone. The [configuration](configs/qwen35_4b.json) pins the inspected model revision. Load its text model only, with 4-bit NF4 weights, double quantization, and BF16 computation on one GPU, with no CPU offload.

The original November 4 search also found the substantially larger [Qwen3.8-27B checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B). Its text weights alone have a theoretical 13.5 GB floor at four bits, before other memory costs. The inspected GPU has 16 GB. This study keeps the original 4B checkpoint frozen and adds pinned Qwen3.5-9B as a same-family reader control; 9B NF4 inference runs fully on GPU at about 7.99 GiB peak allocated memory. Longer-context training fit still needs separate checks.

The [Transformers Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5) documents text-only loading and warns that missing optional DeltaNet kernels cause slower fallback operations. The initial supported PyTorch path was measured. Flash Linear Attention 0.6.0 is now installed for DeltaNet; causal convolution retains its PyTorch implementation. Triton uses locally extracted Python development headers on this host. The [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization) describes NF4 plus LoRA.

## Evaluation protocol

Use the official MuSiQue-Answerable labeled development split, supplied with its original distractor paragraphs. The downloader uses the archive linked by the [authors' download script](https://github.com/StonyBrookNLP/musique/blob/main/download_data.sh). Data files and model weights stay out of Git; hashes and question IDs are recorded in run manifests. Downloads include only labeled train/dev JSONL files. Keep hidden-label test data separate.

The first run is an exploratory 128-question dev pilot, selected by seed-42 hashes of question IDs. A complete dev run uses all labeled development examples. The pilot is a subset of that dev run; neither is an untouched final test set. Use train-only held-out data for future tuning and reserve a final evaluation split before method development.

| Method | Input to solver | Question available during compaction? |
| --- | --- | --- |
| `full` | All supplied paragraphs, without truncation | No compaction |
| `truncate` | First 1,024 context tokens | No |
| `bm25` | Question-ranked whole paragraphs within 1,024 tokens | Yes |
| `summary` | Same model's factual summary, capped at 1,024 tokens | No |

All methods use the same frozen solver, greedy decoding, thinking disabled, and a 64-token answer limit. The prompt requests a short answer without explanation. This is a non-thinking baseline; it does not measure the model's best possible thinking-mode accuracy. The 16,384-token input guard raises an error on overflow rather than relabeling a truncated input as full context or silently skipping it. Summary generation also fails if its full source prompt exceeds the input guard. Any limit change requires a new run directory and fresh comparisons.

The 1,024-token cap covers retained context, excluding the fixed question and instructions. BM25 can use fewer tokens because it prefers whole passages; it truncates the top-ranked passage only if no whole passage fits. This is a matched token-cap comparison, not exact equal lengths. Standard summaries may hit the generation limit and lose facts; the limit-hit rate and actual notes are recorded.

Answer EM and token F1 use the [official metric's normalization and answer-alias policy](https://github.com/StonyBrookNLP/musique/blob/main/metrics/answer.py). This harness does not predict supporting paragraph IDs and does not claim official support F1 or MuSiQue-Full answerability scores. It reports answer scores by hop count. Complete literal retention of gold supporting paragraphs is an additional post-inference diagnostic for extractive methods; it is not a semantic summary-quality score.

In the original four baselines, gold answers, aliases, decompositions and supporting flags are used only for scoring/diagnostics. Query-blind compressors and verifiers never receive development questions or labels. The new study adds explicitly labeled oracle controls, post-hoc decomposition probes, and a train-only prompt optimizer; their label boundaries are documented in the [experiment plan](docs/experiment-plan-2026-11-10.md). These are evaluation/training procedures, not deployment compactor inputs.

Every prediction records raw output, retained context, token counts, output-limit flags, generation time, compaction time, end-to-end time, and peak allocated GPU memory. Summary cost includes its source input and generated output, even when the solver input is shorter. Total model tokens count compactor input/output plus solver input/output. CPU BM25/tokenization time counts toward end-to-end latency. One model warmup is excluded. A lower retained-token count does not imply lower total cost.

Results append one question/method at a time. Rerun the same command to resume; changed code, prompts, configuration, data hashes, selected IDs, methods, or package versions require a fresh output directory. A torn final JSONL append can be recovered; earlier corruption fails. Run only one writer per output directory.

## GPU setup and launch

Requires Python 3.10+, an NVIDIA driver compatible with the installed PyTorch CUDA wheel, enough disk for the checkpoint/environment/data, and outbound access to Hugging Face, PyPI, and the authors' Google Drive archive. The runner creates a project-local virtual environment without modifying system packages. Inspect available disk and other GPU processes before starting; never terminate unrelated jobs.

On `gpu-box`, from this checkout:

```bash
bash scripts/run_gpu.sh pilot
# After inspecting pilot predictions, timings, and memory:
bash scripts/run_gpu.sh full
```

The pilot runs a two-step QLoRA check on **training data**, with masked prompt labels, rank-16 adapters on all linear layers, batch size one, gradient checkpointing, and a 2,048-token training cap. It verifies finite losses, finite/nonzero gradients, and actual adapter parameter changes. Its report includes actual sequence lengths and measured peak memory. This is a feasibility check, not a trained compactor or a fine-tuned accuracy baseline. No smoke-test adapter is reused by the frozen-solver evaluation. Longer training contexts need separate checks:

```bash
.venv/bin/python -m slm_baselines.peft_smoke --max-seq-length 4096 \
  --output artifacts/qlora-smoke-4096.json
```

The first installation resolves `requirements.txt` and saves `artifacts/environment-freeze.txt`. Bounds are bootstrap constraints, not a verified lockfile; preserve the freeze from the first successful GPU environment. Subsequent runs reuse the environment. Check actual sequence lengths before interpreting a training-cap test as evidence for that length.

If Google Drive downloading fails, manually obtain the archive from the authors' link and put it at `data/musique/musique_v1.0.zip`, then rerun. No Hugging Face account token is required for this public checkpoint.

Useful separate commands:

```bash
python3 -m unittest discover -s tests -v
python3 -m slm_baselines.data
python3 -m slm_baselines.evaluate --dry-run --output artifacts/plan
python3 -m slm_baselines.evaluate --limit 128 --methods full truncate bm25 \
  --output artifacts/qwen35-4b-dev128-extractive
```

The dry run validates labeled data and the experiment identity without loading model weights. Tests use synthetic examples and the Python standard library; no model download is needed.

## Git tracking

Original baselines are maintained on `codex/musique-baselines`; the new GPU worktree is `/home/gpuworker2/slm-memory-experiments`, branch `codex/memory-instructions-experiments`. Existing proposal/course notes are preserved. Large runtime artifacts remain ignored. The desktop copy still rejects local Git metadata writes; the GPU repository contains the real commits, and a Git bundle is exported for transfer.

Large artifacts are ignored. After a real run, copy the small metrics, environment, and hardware reports into a dated subfolder under `results/` and commit them along with a note identifying the run manifest/hash and where predictions are stored. Do not commit SSH keys, tokens, caches, model weights, virtual environments, or full dataset copies.

## Original baseline continuation workflow

`scripts/finish_baselines.sh` waits for an active accelerated pilot writer, resumes incomplete predictions if needed, validates the complete 512-prediction pilot, saves its metrics and assessment, and commits those small reports before launching all 9,668 full-development predictions. After the full run it validates and commits the reports. A separate workflow lock prevents duplicate continuation jobs. A changed source/dependency signature fails instead of mixing results.

The original run used an independent session with `setsid -f`. Its logs remain available:

```bash
cat artifacts/completion-state.txt
tail -n 5 artifacts/pilot-fla.log
tail -n 5 artifacts/full.log
```

For reproducing an incomplete original workflow, restart it with:

```bash
setsid -f bash scripts/finish_baselines.sh > artifacts/completion.log 2>&1 < /dev/null
```

The four methods run sequentially with one frozen model. Summary generation measured about 25 seconds per question on this host. The first PyTorch-reference partial pilot is preserved in `artifacts/qwen35-4b-dev128` and excluded from accelerated-run results. Initial runs may include Triton shape-compilation overhead after the single warmup.

## New memory experiments

`experiments/run_queue.py` runs the train-only prompt search, reader controls and B sequentially. `experiments/run_followups.py` runs larger-reader comparisons, evidence probes and the native-thinking pilot; `--native-only` resumes the last phase. Each inference phase has its own manifest, lock and append-only results. Use the original GPU repository's virtual environment and public model cache, as listed in the [execution plan](docs/experiment-plan-2026-11-10.md). From the new GPU worktree, `tools/experiment_progress.py` prints a read-only progress snapshot. Do not start another GPU writer while a phase is active.

## MISeD meeting/dialogue baselines

The [complete PPL budget comparison](results/retrieval-memory-20261117/main/ppl-budget-interpretation.md)
now scores all 15 frozen conditions on 576 training questions (8,640 validated
reference likelihoods). Full transcript scores 4.0784 question-geometric PPL;
retrieval-only 2,048 is best compact at 5.0960. All four hybrids have higher NLL
at the same nominal total ceiling, and aware writing has no established benefit.
The report includes pooled PPL, paired meeting-bootstrap intervals, budget
figures and validation. Original memories, answers and F1-based frozen choices
are unchanged; validation/test meetings remain unrun.

The [MISeD runner and GPU launch instructions](docs/mised-baselines.md) cover a train-only 2×2 transcript/history compaction comparison plus truncation, BM25, and no-history controls. On November 12, smoke completed 280 predictions and the 30-meeting pilot completed all 4,032 predictions on `gpu-box`; both passed artifact validation. All 14 CPU tests and official data checks passed. Pilot lexical reference F1 is 23.86 for full context, 23.36 for BM25, 21.76 for transcript memory, 21.62 for history memory and 20.76 for both memories. [Completed reports and limitations](results/mised-20261112/report.md) are saved locally. These are exploratory training-partition overlap scores; grounded human review remains unscored.

The November 18 [retrieval-aware memory study](results/retrieval-memory-20261117/main/interpretation.md) completed all 8,640 comparison rows, 2,304 retrieval-selection rows and 180 budget-compliant memories on the same 30 training meetings. With the revised zero-shot reader, reranked retrieval-only scores 29.22 lexical F1 versus full context 29.85; all four ordinary/aware memory-plus-retrieval hybrids score lower, and aware-versus-ordinary differences are small with intervals spanning zero. These are within-run training comparisons; reader/prompt/chunking changes prevent attributing differences from the original pilot solely to retrieval. [Protocol and length-control amendments](docs/retrieval-memory-experiment.md), [metrics](results/retrieval-memory-20261117/main/report.md), [source review](results/retrieval-memory-20261117/main/qualitative-review.md), and cost/sensitivity figures are preserved. Validation/test inference remains unrun.
# compaction_for_slm
