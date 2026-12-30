# Seven external test panels

**30 December 2026 · Supplementary analysis**

Uniform three-task voting improved mean category set micro-F1 over direct category detection in six panels. Five gains survived Holm adjustment across seven tests. The remaining panel, GermEval, showed a large decrease. A budget-matched comparison narrowed most differences. The results support evaluating the component separately in each application.

## Scope and design

The original KBS repository's [ablation folder](https://github.com/JakobFehle/Fine-Tuning-LLMs-for-ABSA/tree/ccb7736e971c5999a09489de79cdbe1d1b265068/results_ablation) contained a placeholder. Two other official author releases supplied compatible outputs. We studied 6,492 test positions, three source tasks and five seeds per task. We retained all 105 prediction files in the defined panel and checked every record's accompanying gold projection against its source test file. All test positions in these files have at least one opinion.

The analysis uses frozen predictions from separate language-specific or domain-specific experts. No training, translation or model generation was performed here. The component being transferred is the aggregation rule. The original learned correction, prompt mix and six-to-eight-source configurations were not reproduced on these panels. The five runs within each panel share the same test items. The 677 Spanish records also appear in the separate Spanish CPU study.

Read [protocol.md](protocol.md) for the fixed design. We recorded its digest, the input inventory, configuration metadata and analysis code in [frozen.sha256](frozen.sha256) after a schema and alignment inspection but before computing comparative scores. The local lock records the analysis procedure. It provides no independent timestamp or evidence that these public benchmark data were previously unseen.

## Primary analysis

Each seed contributes one direct ACD prediction, one projection of ACSA onto categories and one projection of TASD onto categories. A category is present if at least two streams support it. We report the arithmetic mean of five seed-specific micro-F1 values. Scores are percentages and changes are percentage points. The last column compares the vote to a second three-source budget using circularly adjacent seeds of direct ACD. This last comparison is descriptive.

| Corpus | Items / clusters | Direct ACD | Three tasks | Gain [95% CI] | Holm p | Gain vs three ACD seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Czech | 757 / 755 | 83.84 | 84.98 | +1.15 [0.58, 1.71] | 0.00052 | −0.06 |
| Spanish | 677 / 250 | 84.30 | 85.96 | +1.66 [0.99, 2.35] | 0.00018 | +0.46 |
| French | 583 / 120 | 81.35 | 82.03 | +0.68 [−0.06, 1.38] | 0.06951 | +0.13 |
| Dutch | 450 / 100 | 82.17 | 83.45 | +1.28 [0.43, 2.18] | 0.01054 | −0.03 |
| Russian | 902 / 103 | 87.37 | 88.46 | +1.09 [0.51, 1.68] | 0.00150 | +0.33 |
| MobASA | 1,028 / 1,028 | 94.76 | 95.65 | +0.89 [0.46, 1.33] | 0.00025 | +0.37 |
| GermEval | 2,095 / 2,093 | 47.17 | 42.08 | −5.09 [−6.18, −4.02] | 0.00007 | −4.74 |

Differences are calculated before rounding. Each comparison to one direct model uses a 10,000-draw paired cluster bootstrap and 100,000 two-sided cluster swaps with the same allocation across all seeds. Holm adjustment covers seven primary tests. Confidence limits are pointwise percentiles. Very small swap probabilities are Monte Carlo estimates. GermEval had zero draws as extreme as the observed absolute difference, so its raw value is the finite floor 1/100001. See [primary.csv](outputs/primary.csv) for extreme counts and approximate Monte Carlo standard errors.

We verified 2,612 sentence IDs, verbatim texts and review identifiers for Spanish, French, Dutch and Russian against a separate [SemEval XML mirror](https://github.com/YaxinCui/ABSADataset/tree/175bdc1ead020dae16e4e356c849901cedf4e3cf/SemEval2016Task5/test). Six additional annotated Russian XML sentences lacked rows in the author release and were outside this panel. Czech and the German datasets lack corresponding review mappings here and use canonical text groups. This cannot eliminate shared-author dependence. The intervals and tests condition on the five released fits. In the first six panels the direction was positive for every seed. In GermEval only one seed improved and the changes ranged from −16.11 to +9.91 points. These five observations provide little evidence for transfer to a new training seed in that domain.

## Why GermEval needs separate interpretation

GermEval had 17,733 empty parsed responses in 31,425 source-item combinations. Of those empty responses, 10,003 had the literal raw output `0` and 447 were blank after trimming. At least two sources were empty on 59.24% of seed-item combinations. The vote returned an empty list on 62.18%, compared to 54.05% for direct ACD. In the other six panels the worst source-specific empty rate was below 0.23%. These diagnostics were computed after the main scores. They describe a plausible failure mechanism. The archived outputs alone cannot explain why the sources were empty. No response was removed or repaired.

The Fehle release supplies 2,095 matched transport items in this file. The upstream repository describes a larger GermEval benchmark. This analysis addresses only the released aligned subset. The German `inclusion` directory refers to MobASA, and `transport` to GermEval 2017. Both concern public transport, with different annotation schemes. Their scores should be compared within panel.

## Secondary checks

The first column gives the ACD three-task minus direct multiset micro-F1 difference in points. The remaining columns show category-polarity set micro-F1 percentages. For two sources the inclusive half threshold acts like union on sets, while the lower count acts like intersection.

| Corpus | ACD multiset gain | Direct ACSA | Projected TASD | Inclusive pair | Lower-count pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| Czech | +1.89 | 75.69 | 74.49 | 74.88 | 75.36 |
| Spanish | +2.42 | 80.46 | 78.77 | 79.27 | 80.03 |
| French | +2.69 | 73.38 | 72.69 | 72.66 | 73.50 |
| Dutch | +3.21 | 76.23 | 75.02 | 75.77 | 75.47 |
| Russian | +1.81 | 80.38 | 79.49 | 79.91 | 79.97 |
| MobASA | +1.38 | 88.78 | 88.05 | 88.08 | 88.77 |
| GermEval | −3.69 | 38.78 | 38.31 | 51.36 | 20.99 |

The inclusive ACSA pair lost to direct ACSA in six panels. Its largest gain arose in the panel with unusually frequent empty outputs. The cross-lingual repository's [extraction code](https://github.com/JakobFehle/Cross-lingual-Transfer-Strategies-for-ABSA/blob/36d9653a85bfe569f8db61b9a70e9f072e78ccb2/src/llm/test_llm.py#L91-L111) contains explicit deduplication of ACD and ACSA output labels. Results based on retained counts therefore depend on the representations in the saved records. Treat these additional outcomes and three-direct comparisons as descriptive. Matching the number of source records does not equate generation latency, memory use or monetary cost.

## Evidence and provenance

- [Fehle, Hellwig, Kruschwitz and Wolff, LREC 2026](https://aclanthology.org/2026.lrec-1.635/) and the [pinned cross-lingual release](https://github.com/JakobFehle/Cross-lingual-Transfer-Strategies-for-ABSA/tree/36d9653a85bfe569f8db61b9a70e9f072e78ccb2). These five restaurant panels used Gemma 3 4B IT.
- [Fehle, Donhauser, Kruschwitz, Hellwig and Wolff, KONVENS 2025, pp. 213–227](https://aclanthology.org/2025.konvens-1.19/) and the [pinned German release](https://github.com/JakobFehle/German-ABSA-in-the-Wild/tree/b4b3bc2c89998ef2f35af0969a3cd59c5a12aad5). The two German panels used Llama 3.1 8B.
- The [input inventory](inputs.csv) lists 112 original URLs, Git object identifiers, lengths and SHA-256 digests. [Configuration metadata](config_metadata.csv) gives the per-stream models, seeds and source URLs. These are original-language, original-test `orig-o` runs. We excluded already-studied restaurant languages, alternative translation settings, missing test corpora and incomplete task sets. Hotel had no TASD stream or accompanying public test input in this release. The B2B source texts were unavailable.
- The two release roots did not supply a blanket redistribution license. This package shares analysis code, provenance and aggregates only. No raw reviews, per-item labels, author handles, social post URLs or individual predictions are included. Review the source-specific permissions and organizational requirements before obtaining or sharing any underlying data.

## Reproduction

Run the following from this directory using Python 3.12 and NumPy 2.3.5. Choose private storage outside the distribution folder for inputs and fresh output paths for reruns. Use a working copy. The source connection in the audit was the GitHub connector. We verified every fetched blob and tested the local verification path. The direct raw-URL download path requires external access and was not exercised end-to-end here.

```bash
python -I -m pip install -r requirements.txt
python -I test_transfer.py
python -I fetch.py /path/to/private-inputs
python -I fetch.py /path/to/private-inputs --verify-only
python -I transfer.py /path/to/private-inputs /path/to/new-results
python -I verify.py /path/to/private-inputs /path/to/new-results /path/to/new-results/seed_sensitivity.csv
python -I verify_reviews.py /path/to/private-inputs /path/to/new-results/review_check.csv
```

The optional XML check can use an existing private directory via `--xml-dir` with the filenames `es16test.xml`, `fr16test.xml`, `nl16test.xml` and `ru16test.xml`. All four digests must match. The main analysis uses the Fehle files only.

The independent counter implementation agreed on all 315 system/seed results under both metrics, all seven main differences and the seven Holm adjustments. The 15 unit tests passed. The first report is [primary.csv](outputs/primary.csv). Additional evidence includes [seed-specific scores](outputs/seed_scores.csv), [five-seed means](outputs/five_seed_means.csv), [alignment and empty-output counts](outputs/alignment.csv), [post hoc failure analysis](outputs/seed_sensitivity.csv) and [review mapping checks](outputs/review_check.csv). Scores in CSV are fractions unless marked `_pp` or `_pct`.
