# Spanish restaurant reviews with and without opinions

This supplementary experiment examines whether a bounded correction to ordinal voting improves on a development-selected individual classifier when sentences without opinions are retained. All experts were trained locally on Spanish, using sparse features on a CPU. No generated responses, released predictions or externally trained model weights enter this analysis. The correction rule is shared with the main study. This implementation uses different base classifiers and a fixed regularization parameter for the correction. It tests robustness to those changes and to inclusion of sentences without opinions. It cannot isolate the effect of language or architecture.

## Findings

Multiset micro F1, as a percentage, for 850 eligible test sentences in 261 reviews. The first row concerns category detection. The second requires category and polarity to match.

| Task | Best single on development | Uniform | Weighted | Selected | Selected − single, pp (95% CI) | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| ACD | 65.74 | 64.14 | 63.72 | 64.14 | −1.60 [−3.21, 0.06] | 0.38772 |
| ACSA | 55.20 | 52.43 | 54.54 | 54.65 | −0.55 [−2.15, 1.01] | 1.00000 |

The direct character model ranked first on the expert calibration split for both tasks. The selected rule did not outperform that model on either test task. Of the eight planned contrasts, only the ACSA difference between uniform voting and the selected single model survived Holm adjustment. Uniform voting scored 2.77 percentage points lower (95% CI −4.23 to −1.32, adjusted p = 0.00288). These are exploratory comparisons within this experiment. Failure to reject a difference does not establish equivalence.

On ACD, the selected correction weight was zero. Relative to the single model, uniform voting raised correct extras from 13 to 20 but false extras from 22 to 45. Its false alarms on the 173 empty sentences increased from 56 to 77. In this setting, uniform voting did not reproduce the earlier reduction in false repeats.

On ACSA, the selected correction weight was 0.10. Compared with uniform voting, this changed predictions for 317 sentences. False alarms on empty rows fell from 82 to 40. Correct extras also fell, from 15 to 9, and false extras fell from 63 to 15. Multiset precision rose from 49.38% to 63.05%, while recall fell from 55.88% to 48.23%. Test macro F1 fell from 22.08% to 20.04% despite the calibration safeguard. The multiset micro F1 advantage over uniform voting was 2.22 pp (pointwise 95% CI 0.63 to 3.81, raw p = 0.00843, adjusted p = 0.05901). The comparison with reliability weighting gave 0.11 pp (−1.07 to 1.28, adjusted p = 1). These results do not support a general advantage for the learned correction.

## Corpus and access

The source is SemEval-2016 Task 5, Spanish restaurants, sentence-level subtask 1. Cite [Pontiki et al., 2016](https://aclanthology.org/S16-1002/) and consult the [task organizers' data page](https://alt.qcri.org/semeval2016/task5/index.php?id=data-and-tools). The Spanish contributors include Universitat Pompeu Fabra and Universidad de Jaén. Section 3 of the paper describes dataset-specific licenses through META-SHARE. Current Spanish resource-specific terms could not be verified. The public mirror is a provenance reference and is insufficient to establish permission. Obtain or confirm the appropriate access and use terms before retrieval, publication or sharing. No raw data, predictions by sentence, learned parameters, review identifiers or review excerpts are distributed here.

The exact XML copies were retrieved from [YaxinCui/ABSADataset at the pinned revision](https://github.com/YaxinCui/ABSADataset/tree/175bdc1ead020dae16e4e356c849901cedf4e3cf/SemEval2016Task5), in the original SemEval2016Task5 folder. A third-party mirror may differ from the organizer files. Both Git blob IDs were checked during retrieval. The program verifies SHA-256 against constants in sources.py and the lock receipt before parsing either file.

| Local name | Mirror path under SemEval2016Task5 | Git blob |
|---|---|---|
| es16train.xml | train/restaurants_train_spanish.xml | 6c51100ac876a436808d8aac1ec43e4b3b73dd28 |
| es16test.xml | test/restaurants_test_spanish.xml | b0d3277d5b5787cdb52c5e18d3971aadc58336e9 |

All 677 test sentences with opinions matched the Spanish panel of the separate transfer study in ID, text and order. These exercises therefore share test observations and must not be pooled as independent replications. The Spanish XML adds 173 in-scope sentences without opinions. The analysis plan was recorded after inspection of inventories, counts, scope, overlap and linkage. Decisions and code hashes were saved in the training-only receipt before scoring this experiment. This local check offers no independent timestamp or guarantee of blindness. It is not a public preregistration.

## Partition and controls

The training XML contains 2,070 sentences from 627 reviews. Excluding 124 flagged out of scope and the single sentence containing conflict polarity leaves 1,945 sentences from 617 reviews. The exclusion removes the entire conflict sentence, including its other annotation. Build connected components by linking reviews sharing a canonical sentence. Canonical keys retain letters and digits after NFKC and case folding. Sort the review IDs per component. Compute SHA-256 of the seed and sorted IDs, separated by zero bytes. The first 16 hex digits modulo 100 select the role using cut points 65, 80 and 90. This deterministic assignment produced the following counts.

| Role | Sentences | Reviews | Empty sentences | Opinions |
|---|---:|---:|---:|---:|
| Vocabulary, model banks and memory | 1,300 | 398 | 219 | 1,808 |
| Expert thresholds, reliability weights and single model | 218 | 91 | 20 | 353 |
| Ordinal correction fitting | 182 | 65 | 22 | 267 |
| Correction weight | 245 | 63 | 59 | 290 |

The 881 raw test sentences came from 268 reviews. Excluding 31 out-of-scope rows leaves 850 sentences in 261 reviews with 1,072 opinion annotations. There were no shared train and test review IDs. However, 25 test sentences exactly matched training text. Under normalization, 52 sentences from 47 reviews matched. The full analysis retains the original in-scope distribution, including these overlaps. It cannot be interpreted as fully text-disjoint. The retrieval model always removes matching normalized training sentences from its candidate list.

The strict sensitivity excludes all test reviews sharing any normalized sentence with any raw training review, including out-of-scope rows on both sides. This leaves 647 in-scope sentences from 214 reviews. Keeping the first of identical normalized full test review sequences leaves 646 sentences from 213 reviews, with 124 empty rows and 838 opinions. Counts were independently recomputed in verify_inputs.py. Recurrent short expressions need not identify the same underlying review. These exclusions change the sample as well as reducing overlap.

| Cohort | Task | Selected − single, pp | Selected − uniform, pp |
|---|---|---:|---:|
| Strict | ACD | −1.54 [−3.40, 0.41] | 0.00 [0.00, 0.00] |
| Strict | ACSA | −0.62 [−2.35, 1.05] | 1.84 [−0.06, 3.68] |
| Only the 677 sentences with opinions | ACD | −0.97 [−2.65, 0.71] | 0.00 [0.00, 0.00] |
| Only the 677 sentences with opinions | ACSA | −1.26 [−2.87, 0.27] | 1.19 [−0.44, 2.80] |

## How the experts and correction work

1. Normalize model inputs by Unicode NFKC. Fit two independent TF–IDF vectorizers with lowercase text, minimum document frequency two, sublinear term frequency, L2 normalization and float32 matrices. Use word unigrams and bigrams with at most 12,000 features, and word-boundary character 3–5-grams with at most 16,000 features.
2. Within each representation fit separate binary logistic models for count at least r, with r running from one to seven. The three target encodings have 12 categories, 36 category–polarity pairs and 72 pairs divided by explicit versus NULL target status. The last encoding predicts a status from text, without extracting spans. Fit liblinear logistic regression with C = 3, seed 2026 and a 1,000 iteration limit. Positive weight is the lesser of 12 and the square root of the negative-to-positive count ratio. Constant labels use their constant probability. Apply a cumulative minimum to each predicted survival vector. Thresholds maximize native-encoding multiset micro F1 on the 218-sentence partition. Use one threshold per bank from 0.05 through 0.95 in steps of 0.025, with larger thresholds winning ties. Empty predictions are allowed.
3. Project counts by summation over omitted fields and cap at seven. Both word and character banks contribute to each applicable encoding. This gives six views for ACD and four for ACSA. They share training data and features. Select the strongest single view by projected calibration multiset micro F1, with deterministic native-encoding and word-first order on ties. For the weighted comparator use these projected F1 values as nonnegative normalized voting weights. The uniform comparator gives all views equal weight. Count each level with support of at least one half.
4. For each task, fit one logistic correction model across label and level candidates backed by at least one expert. Its standardized features include each view's threshold indicator and count divided by seven, vote mean and population standard deviation, log(1 + level), logit training prevalence for that level, direct word and character presence logits, their absolute probability difference, and a neighbor logit. Clip logit inputs to [0.0001, 0.9999]. Retrieve the top 15 nonmatching training sentences by 0.6 word plus 0.4 character cosine similarity, with file order breaking ties. Weight by nonnegative similarity to the fourth power and add prior mass 0.01 using empirical training prevalence. The correction uses liblinear with fixed C = 0.1, seed 2026 and a 1,000 iteration limit. Unsupported levels receive zero probability. Apply cumulative minima. The fresh correction uses one fixed fit and omits the earlier study's separate candidate search and fallback for the unrestricted ordinal model.
5. On the 245-sentence partition mix the learned probabilities with the uniform vote using weights 0, 0.10 or 0.25 for the learned part. Decode at an inclusive threshold of 0.5. Require a strict increase in multiset micro F1 with no decrease in presence micro F1 and no more than 0.005 loss in macro F1 relative to uniform. Use the smaller weight on ties. With four or six views, a weight of 0.10 can change only tied decisions. The training and scoring phases refit the same deterministic models from exactly the same training subsets. Neither phase refits on development.

## Inference and files

The unit of resampling is the review. Multiset F1 equals twice the sum of matched counts divided by total predicted plus total gold counts. Counts are matched separately by sentence and label. Only predictions are capped. Presence F1 uses binary counts. Macro F1 averages per-label presence F1 over the fixed 12 or 36 labels, with zero for a zero denominator. First-copy matches measure presence. Extra-copy true positives and false positives count the remainder. An empty-row trigger is at least one emitted label on a sentence with zero annotated opinions.

Pointwise percentile intervals use 20,000 paired whole-review bootstrap samples, recomputing nonlinear scores in each draw. Two-sided randomization swaps paired system outputs within a review as a block, using 99,999 independent draws and adding one to the extreme count and denominator. Ties count as extreme, checked by integer cross multiplication. When the observed difference is zero, p equals one without simulation. Holm adjustment covers the eight planned full-cohort tests, including identical contrasts after fallback. Independent Monte Carlo draws can produce slightly different raw p-values on identical contrasts. These tests assume exchangeability under the swap null. Reviews may still share authors or businesses. Intervals condition on the fitted models and omit split or retraining variability. The strict and opinion-only contrasts are descriptive and have no adjusted tests.

- PLAN.md records the design. results/freeze.json contains the split, expert thresholds, view scores, calibration trials, input and source digests. Its SHA-256 is 9597d644801bccb83b1323d4bd37ff4d92325092fe1d996cc81a948b971608cc.
- results/metrics.csv stores 24 rows for two tasks, three cohorts and four procedures. F1, recall and precision are fractions.
- results/contrasts.csv gives first minus second in percentage points, changed sentence counts, intervals and full-cohort tests. The eight contrasts form an experiment-specific family. No joint error guarantee across other studies is implied.
- results/input_audit.json contains counts only. test_spanish.py checks projections, inclusive ties, grouping, strict exclusions, count identities, exhaustive small swap cases, Holm and aggregate table consistency.

## Reproduction

Use CPython 3.12.16 and the pinned packages. Run the following in this directory with approved local XML copies in a private directory outside the output package. Keep original line endings because the source files are hashed. The optional mirror retrieval command is appropriate only for authorized use. The ordinary verification command never downloads anything.

```sh
python -m pip install -r requirements.txt
# Optional authorized retrieval
# python -B sources.py /private/xml --fetch-with-permission
python -B sources.py /private/xml
python -B verify_inputs.py /private/xml
python -B spanish.py freeze /private/xml /private/new-run
python -B spanish.py score /private/xml /private/new-run
python -B -m unittest -v test_spanish
```

Use a fresh directory for freeze. The scoring phase checks exact agreement with that receipt before opening the test file. The program passes only text, with labels and review IDs removed, to prediction. Both primary runs in the tested environment regenerated byte-identical metrics and contrasts. Numerical results may differ across numerical libraries or architectures. To verify linkage independently, supply the original Spanish JSONL test file from the transfer experiment to verify_inputs.py with the optional --fehle-test argument. No Fehle inputs are required to fit or score the Spanish models.
