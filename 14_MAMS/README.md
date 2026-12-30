# English MAMS control for category detection

This descriptive control uses the MAMS-ACSA annotation track to test category detection on sentences with multiple different categories. Each category appears at most once in each sentence across all three XML partitions. A repeated category in a prediction is therefore an error under count scoring. This design can reveal the cost of false copies but cannot reveal a model's ability to recall correct repetitions. It is an adapted ACD task. It does not measure the official task of predicting sentiment for a supplied category.

## Data and exclusions

Cite [Jiang et al. (2019)](https://aclanthology.org/D19-1654/). The [source repository](https://github.com/siat-nlp/MAMS-for-ABSA/tree/cddcdb0f423b3fdb2c76b70744737abed3a00d17/data/MAMS-ACSA/raw) contains the original train.xml, val.xml and test.xml files. The repository root carries an Apache 2.0 license. Check applicable dataset and review rights separately before retrieval or reuse. This directory includes no raw sentences, annotations or per-sentence predictions. The raw Git blob IDs checked against the pinned commit were 38286d494316183ebbfeaabb1bd9414bf5ec5a18, a5a76e89d7dc06cb2022ea0ec5188f9e3d642fa8 and 182341f209d3f6ce0fc4b6c7ce8391484cd4f166 in train, validation and test order. SHA-256 values are stored in fetch.py and the training receipt.

The prior-corpus check used all eight original normalized restaurant JSONL files, complete English SemEval 2015 and 2016 and Spanish SemEval 2016 restaurant XML train and test, and the five original-language restaurant test panels in the transfer analysis. It compared complete sentence strings after NFKC, case folding and alphanumeric filtering. The resulting overlap.json contains file digests, aggregate counts and zero-based positions to exclude. Exact canonical matching cannot rule out near-duplicates, shared review sources or exposure during earlier pretraining. These lexical models use no pretrained weights.

| Partition | Original rows | Prior matches | Kept | Use |
|---|---:|---:|---:|---|
| Training | 3,149 | 19 | 3,130 | 2,540 for experts, 590 for calibration |
| Validation | 400 | 4 | 396 | 236 to fit correction, 160 to choose weight |
| Test | 400 | 4 | 396 | Evaluation only |

No empty keys, duplicate keys within a partition or matches across MAMS partitions were found. All 396 test keys are unique. The XML supplies no review IDs. Resampling normalized text here reduces to resampling sentences. It cannot account for correlations among different sentences that originated in one review. The overlap checks and inspection of schemas and repetition counts preceded the protocol lock. The plan is retrospective and internally timestamped only by the order of operations. There is no public preregistration.

## Model and scoring

The program imports the adjacent Spanish experiment's CPU model code. It changes the label dimensions to eight categories and 24 category–polarity pairs and supplies only these two encodings. Each uses word and character TF–IDF and independent logistic models for supported count thresholds through seven. With no repeated gold categories, these models have no learned positive class above level one within either encoding. The two ACSA models can nevertheless predict multiple polarities for one category. Summing their predicted counts across polarity can then yield false category copies. Direct category models produce at most one copy.

Expert thresholds and reliability weights use only the 590 calibration sentences. The fixed direct baseline uses words. The best single view on calibration was direct character ACD. Uniform voting keeps each level supported by at least two of the four views. Weighted voting uses each view's projected calibration multiset F1. For correction, a standardized logistic model with C = 0.1 uses expert votes, counts, training priors, direct lexical probabilities and top-15 training neighbors. Weight choice requires higher multiset F1, no lower presence F1 and at most 0.005 macro loss. Of 0, 0.10 and 0.25, the latter two tied on validation and 0.10 was retained. Only ties can change at this weight. The four views share data and overlap in features. The experiment does not isolate the effect of task diversity.

Gold labels are never repeated here. Let T denote the number of correct first copies, G the number of gold categories summed across sentences, P the total predicted copies and E the predicted extras. The two scores are 2T / (P + G) for multiset micro F1 and 2T / (P − E + G) for presence micro F1. Their difference for a fixed prediction is entirely due to false extras. When comparing different systems, the first-copy decisions can change as well. A presence-only score is a direct deduplication control.

The 95% percentile intervals are pointwise and use 20,000 paired normalized-text bootstrap samples conditional on this training split and these fitted models. The same draws are used for both score definitions. No p-values, additional rejection family or independent confirmation claims are attached to this control.

## Results

The 396 retained sentences have 890 gold categories, with two to five per sentence. Scores are percentages.

| Procedure | Presence F1 | Multiset F1 | Correct first copies | False first copies | False extras |
|---|---:|---:|---:|---:|---:|
| Direct word | 84.33 | 84.33 | 751 | 140 | 0 |
| Calibration-best single, direct character | 84.07 | 84.07 | 760 | 158 | 0 |
| Uniform vote | 84.98 | 81.93 | 764 | 144 | 67 |
| Weighted vote | 84.76 | 84.76 | 748 | 127 | 0 |
| Selected correction | 85.03 | 85.03 | 744 | 116 | 0 |

Uniform voting emitted 67 false extras in 61 sentences. Collapsing those predictions to presence improved its score by 3.05 pp without fitting a correction. The selected procedure scored 3.10 pp higher than uniform voting under count scoring (95% interval 2.06 to 4.12). Its difference in presence F1 was only 0.045 pp (−0.76 to 0.83). The reduction in false first copies came at a cost of 20 correct first copies. The weighted comparator also emitted zero extras. Under both metrics, the selected procedure differed from the weighted vote by 0.27 pp (−0.52 to 1.06) and from direct word ACD by 0.69 pp (−0.38 to 1.77). A large difference against unmodified uniform voting on this corpus does not establish a general benefit over simpler controls.

## Post-lock correction and audit trail

During validation, a discrepancy appeared between the six paired presence differences and differences computed from the individual score table. In the initial paired reducer, NumPy Boolean addition counted the union of predicted and gold category indicators. F1 requires the sum of their cardinalities. The fix casts the binary presence indicators to signed 64-bit integers before grouping. We repeated scoring with the original model decisions. The five individual metric rows, six multiset contrasts and all model choices remained unchanged. The supplied presence intervals and differences use the corrected denominator. The Spanish program passes integer count arrays to this reducer and its paired estimates were unaffected.

The original training receipt remains in results/original_freeze.json with SHA-256 7e71b1e12ad63d80368afe802d61db71925e549e68104d10519b0c2ad1a68519. The post-correction copy in results/freeze.json updates only the mams.py source digest. It does not represent a second independent freeze. The scoring command retrains from scratch and verifies the complete corrected receipt before reading test data. The verifier reconstructs the original source digest by reversing the single conversion, checks that both receipts otherwise match, and independently checks both scores and every reported difference. The correction was also checked by applying an integer conversion at the reducer input and comparing aggregate files byte for byte.

## Reproduction

Keep the sibling 13_Spanish folder in place. The model code and package versions come from that directory. No Spanish corpus files are needed for model fitting or scoring. The working environment was CPython 3.12.16. Obtain the three original MAMS-ACSA XML files under appropriate access terms in a private folder. Optional retrieval requires the explicit flag shown below. Run in this directory using a fresh output path.

```sh
python -m pip install -r ../13_Spanish/requirements.txt
# Optional approved retrieval
# python -B fetch.py /private/mams --fetch-with-permission
python -B fetch.py /private/mams
python -B mams.py freeze /private/mams /private/mams-run
python -B mams.py score /private/mams /private/mams-run
python -B verify.py /private/mams /private/mams-run
```

Only the optional overlap reconstruction requires earlier corpora. To repeat it, supply in order the MAMS folder, the original normalized JSONL folder, a private folder containing the six restaurant XML files and the Fehle transfer restaurant folder with one test.json per language. Compare the output to overlap.json.

```sh
python -B overlap.py /private/mams /private/normalized_jsonl /private/restaurants /private/cross/data/restaurant
```

Name the two Spanish files es16train.xml and es16test.xml as in the Spanish experiment. English sources are from the [pinned ABSA preprocessing repository](https://github.com/howardhsu/ABSA_preprocessing/tree/2e62b4664e8c8dfa67191906cdf83642b6009c84/dataset/SemEval). The local names en15train.xml and en15test.xml correspond to 15/rest/ABSA-15_Restaurants_Train_Final.xml and 15/rest/ABSA15_Restaurants_Test.xml. The names en16train.xml and en16test.xml correspond to 16/rest/ABSA16_Restaurants_Train_SB1_v2.xml and 16/rest/EN_REST_SB1_TEST.xml.gold. Use only authorized copies. The full earlier corpora are unnecessary for applying the pinned exclusion mask.
