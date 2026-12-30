# Offline paired model experiment

**Status on 30 December 2026 — implementation and CPU checks only.** No checkpoint was obtained, no machine was booked and no GPU run, model output or measured deployment cost is presented here. The audit environment has Python 3.12.16 and NumPy 2.3.5. It lacks PyTorch, Transformers, PEFT and a visible CUDA device. The [18 CPU checks](tests.log) passed. These include temporary simulated receipts to check six-job and 30-job orchestration and scoring. They cannot establish compatibility, memory use or successful convergence on the actual models. Run the invented-data GPU smoke trial below first.

The [protocol](protocol.md) defines a proposed paired experiment on **one specified, authorized corpus**. Its main outcome is category set micro-F1. Its two within-model contrasts compare three tasks against three direct seeds. A third contrast compares the two three-task ensembles. Every test uses the same rows. Time-capped replay is descriptive. The design tests the vote component only. It does not train or validate the original correction model.

## Models and release differences

| Source | Identifier from release | Configuration evidence |
| --- | --- | --- |
| Cross-lingual, 75 jobs | [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it) | 5–25 epochs, batch 16, learning rate 0.0002, greedy, 256 new tokens |
| German, 30 jobs | [meta-llama/Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B) | 3–7 epochs, batch 16, learning rate 0.0002, linear schedule, greedy, 200 tokens |

The German model is the **base** Llama 3.1 8B. The original submitted GPU example named the earlier Meta-Llama-3-8B and left its revision unresolved. Model IDs above come from the two newer release configurations. Their repository pins are [36d9653](https://github.com/JakobFehle/Cross-lingual-Transfer-Strategies-for-ABSA/tree/36d9653a85bfe569f8db61b9a70e9f072e78ccb2) and [b4b3bc2](https://github.com/JakobFehle/German-ABSA-in-the-Wild/tree/b4b3bc2c89998ef2f35af0969a3cd59c5a12aad5). Those pins identify the data/configuration repositories. **The precise upstream model weight revisions were not specified in these records.** This setup records the exact local snapshot commits and digests used in a new comparison. Do not describe it as a replication of the original fits.

We chose the same four epochs, effective batch 16 by accumulation, tokenizer-specific BOS and EOS, German plain completion prompt, 256 generated tokens, constant schedule, optimizer and quantization mode on both sides. The original prompts, checkpoints and learning schedules are not reconstructed. Gemma uses its conditional generation class on text only. LoRA targets the language projections, leaving the vision tower and projector frozen. The Llama worker loads the causal language model. Design references include the [Gemma 3 API](https://huggingface.co/docs/transformers/v4.56.2/en/model_doc/gemma3), [PEFT quantization guidance](https://huggingface.co/docs/peft/en/developer_guides/quantization) and both model cards.

## Data and approval

Each private folder has UTF-8 files `train.jsonl`, `dev.jsonl`, `test.jsonl`. Each nonblank line is one object. An invented example follows.

```json
{"id":"s7","group":"r2","text":"Der Mondbus kam zeitig.","opinions":[{"target":"Mondbus","category":"zeit","polarity":"positiv"}]}
```

Preserve duplicate opinions and sentences without opinions. Use an empty array for the latter and "NULL" or JSON null for implicit targets. Supply unique row IDs and stable review-level group IDs as strings or integers. IDs, groups and normalized text must be disjoint across splits. Resolve collisions by a documented rule before the trial. Grouping missing reviews by text alone weakens inference and must be disclosed. Use an independently held-out dataset when possible. Install the three files together only if permitted. The fit worker requires just train and development files. A custodian can withhold the test file until `seal`.

Complete a private copy of [approval.example.json](approval.example.json). Include the exact corpus/version, provenance and license scope, reviewer, date, platform applicability, basis for local model access and use, and privacy and retention decision. Each scope flag must reflect an affirmative determination. For platform content include an explicit training decision and supporting reference. In particular, a benchmark's presence in a public repository does not resolve platform or third-party restrictions. Where MobASA or GermEval material is involved, resolve those issues before any model training. The script checks recorded scope. It cannot verify legal authority. No real corpus is approved by this package.

## Local prerequisites

Run commands from this folder on a private Linux machine with **one visible BF16-capable CUDA GPU**. Choose a compatible driver and Python environment. The pinned top-level stack in [requirements.txt](requirements.txt) is a candidate for testing. It is not a validated environment lock. Save the complete installed dependency list and driver details alongside the trial record. Use only authorized local wheels and models. The scripts have no downloader, API credentials or upload step. All model loads use local files, safetensors and disabled remote code. Plan storage for the base weights and up to 120 adapter snapshots plus private logs. Check capacity from the smoke run before proceeding. Adapter snapshots exclude optimizer state, so interrupted jobs need a fresh restart.

```bash
umask 077
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -I -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements.txt
python -I -m pip check
python -IB test_paired.py
```

The CPU tests require only Python 3.11+ and NumPy. They create synthetic local temporary files. They neither load nor initialize a model. Use the command below to verify the delivered sources before editing.

```bash
sha256sum -c files.sha256
```

Point `GEMMA` and `LLAMA` at authorized local Hugging Face snapshot directories. Each directory name must be a full lowercase 40-hex commit. Supply the actual complete-machine price in USD/hour using `USD_HOUR`, recording its source and date privately. For local machines the rate can be a documented internal estimate. `PRIVATE` must be a private scratch directory outside this package. The shell variables in these examples refer to values provided by the operator. No model revision or price is guessed here.

```bash
export GEMMA="$HF_CACHE/models--google--gemma-3-4b-it/snapshots/$GEMMA_COMMIT"
export LLAMA="$HF_CACHE/models--meta-llama--Llama-3.1-8B/snapshots/$LLAMA_COMMIT"
```

At initialization, the code checks directory structure, architecture and available safe weights. It records `models.gemma.revision` and `models.llama.revision` with hashes for weights, tokenizer and configuration files in private `plan.json`. Confirm the exact source revisions independently. Directory names and local digests cannot authenticate their provenance. Keep a protected external copy of the approval, code, plan and stage locks.

## Invented-data GPU smoke trial

This optional trial really loads and adapts the two local checkpoints. It trains six miniature jobs on four imaginary training sentences for one epoch with seed 5, checks two development items and decodes three test items. No inferential comparisons are made. Run after accepting applicable model terms. The data check can run without any model or GPU.

```bash
set -eu
D="$PRIVATE/invented"
W="$PRIVATE/smoke-work"
python -IB paired.py examples "$D"
python -IB paired.py check "$D"
python -IB paired.py init "$D" "$W" --corpus invented-smoke --approval "$D/approval.json" \
    --gemma "$GEMMA" --llama "$LLAMA" --models-authorized --usd-hour "$USD_HOUR" --smoke
python -IB paired.py fit "$D" "$W"
python -IB paired.py seal "$D" "$W"
python -IB paired.py predict "$W"
python -IB paired.py protect "$W"
python -IB paired.py score "$D" "$W" "$PRIVATE/smoke-summary"
```

The smoke data are verified against the exact fixtures in [paired.py](paired.py). Never use them to claim benchmark scores. Check the receipts for finite losses, completed stages, actual adapted parameters, model reload, generated token lengths and positive elapsed times. Empty responses are possible after a single update.

## Full comparison on an approved corpus

Use a new run directory. Set `CORPUS` to the identifier in your review record and `DATA` to the private dataset directory. Make a final design record before fitting. Test outcome access must await the prediction lock.

```bash
set -eu
W="$PRIVATE/run-01"
python -IB paired.py check "$DATA"
python -IB paired.py init "$DATA" "$W" --corpus "$CORPUS" --approval "$APPROVAL" \
    --gemma "$GEMMA" --llama "$LLAMA" --models-authorized --usd-hour "$USD_HOUR" --mode nf4
python -IB paired.py fit "$DATA" "$W"
python -IB paired.py seal "$DATA" "$W"
python -IB paired.py predict "$W"
python -IB paired.py protect "$W"
python -IB paired.py score "$DATA" "$W" "$PRIVATE/report-01"
```

Use `--mode bf16` only for a separately declared LoRA sensitivity analysis. Each worker executes in a clean subprocess and verifies its model snapshot. `fit` and `predict` accept an optional `--job gemma_5_acd` or another job ID from the plan. Without that option, they iterate over the entire plan and skip jobs with receipts. A partial directory stops execution. Preserve it and the error record before a documented retry. Use one writer per job. Avoid concurrent runs on the timing GPU.

`seal` validates complete fit receipts and adapter hashes, then opens the held-out file, checks group separation and exports only ID, group and text for inference. The predictor never receives a test label file. `protect` hashes every prediction receipt and its contents. `score` rechecks both stages and input hashes before scoring. These are local integrity controls. A privileged operator could modify local locks, so arrange independent custody for confirmatory work.

## Interpreting the outputs

| File | Interpretation |
| --- | --- |
| `system_scores.csv` and `means.csv` | Seed results and arithmetic means. Set and multiset micro-F1 are fractions. |
| `contrasts.csv` | Three fixed primary paired differences, pointwise percentile intervals, swap tests and Holm adjustment for real runs. |
| `budget_replay.csv` | Shared time caps and coverage, both resident serial processing and full-worker accounting. The cap is simulated from recorded timings. |
| `resources.csv` and `stages.csv` | Worker and phase measurements, optimizer updates, tokens, invalid outputs, latency, allocator peaks and conditional price estimates. |
| `summary.json` | Run class, revision pins, hardware, software, mode and estimated cost summed once over unique workers. |

Do not publish the private work tree. It includes paths, local decisions, evaluation text, adapter snapshots and generated responses. Review the aggregate report for disclosure risk before sharing. Preserve invoices separately from the worker-based cost estimates. See [protocol.md](protocol.md) for the assumptions behind the matched comparisons and the specific limits on interpretation.
