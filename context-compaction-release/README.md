# Question-Agnostic Context Compaction for Small Language Models

Homework 12 project for 11-967 by Shilin Ma. A Qwen3.5-4B writer creates a short synopsis before seeing a question. A frozen reader answers using the synopsis and passages retrieved for the question. The report compares prompting, two judge-trained LoRAs, and a LoRA trained on answer likelihood. The final MuSiQue comparison includes retrieval controls matched to the writers' realized evidence lengths.

## Verify the results

From this directory, run the following with Python 3.11 or later.

```sh
python3 -B verify_results.py
```

The script checks the saved aggregate results and adapter weights against their SHA-256 hashes. It recomputes normalized answer F1 and exact match, final and hop-average perplexity, evidence reduction, and paired passage-group bootstrap intervals for the 146-question MuSiQue panel. It confirms that the R512 control and the four hybrid conditions used identical retrieved passages. It also recomputes the TACO table from 96 saved test outcomes. Perplexity uses saved per-question NLLs. The TACO check uses the recorded pass flags and does not execute generated programs.

To regenerate the two figures used in the report, install Matplotlib and run:

```sh
python3 -m pip install matplotlib
python3 report/plot_results.py outputs report/figures
```

Compile [`report/main.tex`](report/main.tex) with a LaTeX installation that supports PDF figures. The repository URL belongs in the `\projectrepository` command in its preamble.

## Replay a model prediction

The final evaluation used an RTX 4080 with 16 GB of memory. Create a Linux CUDA environment using [the recorded package versions](code/gpu-environment.json) and [dependency ranges](code/requirements.txt), then install `safetensors` if it is missing. The model loader downloads the text weights for the [pinned Qwen3.5-4B revision](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a). It uses NF4 with BF16 computation, greedy decoding, and thinking disabled, as in the final run.

```sh
python3 -B replay_musique.py
python3 -B replay_musique.py --run matched --regenerate-memory
```

The first command checks the archived reader prompt's token hash, reruns the greedy answer, and recomputes the canonical answer NLL. The second also uses the shipped NLL-1250 adapter to regenerate its synopsis from the source passages. It reproduced the stored synopsis, answer, and NLL for case `2hop__70584_198548` on the original GPU. Pass `--run qwen1500` or `--run gpt1000` for the other writers, or select a question with `--id`. The saved retrieval text is reused. Different GPU kernels and package versions may change generations or likelihoods.

## Files and provenance

| Path | Contents |
| --- | --- |
| [`code/`](code/) | Training objectives and launchers, retrieval, writer and reader prompts, evaluation code, pinned configurations, and prompting pilots |
| [`outputs/musique-cases/`](outputs/musique-cases/) | 1,606 question-condition rows with generated answers, notes, evidence, token counts, and NLLs, plus cached retrieval rankings |
| [`outputs/musique-final-matched-20261208/`](outputs/musique-final-matched-20261208/) | Frozen 146-question panel with references and hop targets, checkpoint selection, and results for the main comparison |
| [`outputs/musique-final-judges-20261209/`](outputs/musique-final-judges-20261209/) | GPT-1000 and Qwen-1500 evaluations on the same panel |
| [`outputs/training-and-development-ids.json`](outputs/training-and-development-ids.json) | Source and question IDs, training order, protected 49-question development split, and source-file hashes |
| [`outputs/training-examples/`](outputs/training-examples/) | Full input, both writer outputs, and label for the report's illustrated preference pair |
| [`outputs/official-validation-disjoint-audit.json`](outputs/official-validation-disjoint-audit.json) | Passage-overlap audit for the official MuSiQue validation split |
| [`outputs/prompt-pilots/`](outputs/prompt-pilots/) and [`outputs/title-ablation/`](outputs/title-ablation/) | Early prompting results and development checks on removing passage titles and numbers |
| [`outputs/taco-transfer-20261206/`](outputs/taco-transfer-20261206/) | Pilot split and settings, generated programs and memories, and recorded executable-test outcomes |
| [`adapters/`](adapters/) | Exact evaluated PEFT inference weights for NLL-1250, NLL-1750, Qwen-1500, and GPT-1000 |

The final MuSiQue panel is an audited subset of the official validation split. Each selected source is disjoint from the official training split under exact title-and-text matching. Earlier broad baselines covered official validation. The report describes this prior exposure and the panel's hop imbalance.

Historical training and full-panel evaluation entry points retain their original GPU-host layout in the source and run manifests. The supplied adapter weights support inference. A full retraining run needs the upstream data, model and retrieval downloads, reconstruction of the experiment layout, and access to the historical GPT judge for that arm. Intermediate optimizer states and API-response caches were omitted. The [GPU source snapshot](code/) includes the original training logic and the [MuSiQue prompt-pilot source](code/prompt-pilots/) is from revision `2edce403d2b259661a48b839585e7cacbda2af29`.

## Data credits

- The packaged MuSiQue material reformats a validation subset and one training example from the MuSiQue-Ans release by Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. It includes cached passage selections and derived annotations for this evaluation. [Paper](https://aclanthology.org/2022.tacl-1.31/) · [Dataset](https://github.com/StonyBrookNLP/musique) · [CC BY 4.0 license](https://github.com/StonyBrookNLP/musique/blob/main/LICENSE)
- The coding pilot uses TACO test problems from revision `d593ed0a2becbbc952230bb89be09189bf1056dc`. The package includes selected IDs and evaluation artifacts. Obtain the executable test data from the upstream release. [TACO dataset](https://huggingface.co/datasets/BAAI/TACO/tree/d593ed0a2becbbc952230bb89be09189bf1056dc)
- The archived meeting pilot includes aggregate evaluation results. [MISeD paper](https://aclanthology.org/2024.findings-emnlp.106/)

## Rubric guide

| Criterion | Evidence in the report and package |
| --- | --- |
| Task and dataset (15) | Section 1 explains the question-blind task, data and splits, example, ethics, and preference targets. |
| Evaluation methods (25) | Section 1, Metrics, defines generated F1 and EM, reference-answer PPL, token accounting, and paired intervals. Sections 4 and 5 report QA and executable coding results. |
| Methods (15) | Sections 2 and 3 give the final prompt, pilot variations, LoRA setup, and preference-labeling rules. |
| Required experiments (25) | Sections 2–4 cover prompting, fine-tuning, final comparisons, and error analysis. Section 5 adds the transfer pilot. |
| Reproducibility (10) | The Reproducibility section, this guide, saved results, configurations, adapters, and the verification and replay scripts. |
| Writing (10) | The two-column report, figure captions, and conclusions distinguish development, final evaluation, and transfer. |
