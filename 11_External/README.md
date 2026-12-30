# Reproducing the six-domain study

Read PLAN.md, the rights note and input manifests first. This folder contains analysis code and aggregates. A local text overlap mask identifies excluded line positions only. No test annotations, sentences or item-level predictions are supplied. Data originate from Wu et al., [EMNLP 2025](https://doi.org/10.18653/v1/2025.emnlp-main.128), [M-ABSA release](https://github.com/swaggy66/M-ABSA/tree/dadb0ccd55aa6a7e5de1b38ecaa059e64417c37e). Keep access within applicable research terms. Retain domain sources and the full version register in the accompanying rights note.

## Rebuild

Use a working copy in Linux x86-64, Python 3.12.16. The two runs used one thread for numerical libraries on a shared AMD EPYC 9V74. From this directory, choose empty private paths outside the distribution tree. These commands use example paths. The inputs directory contains data/DOMAIN/LANGUAGE/SPLIT.txt. The original run retrieved the 36 pinned files via the GitHub connector and verified their Git blob and SHA-256 values. The optional raw-URL downloader requires your own authorized network access. The repeat runs used the verified files locally.

~~~bash
python -m pip install -r requirements.txt
sha256sum -c locked.sha256
sha256sum -c prediction_lock.sha256
# Optional acquisition if permitted, or place the 36 matching files under inputs
python -B source.py get /private/inputs
python -B train.py /private/inputs /private/blind /private/new
cmp results/frozen_predictions.csv /private/new/frozen_predictions.csv
cmp results/calibration.csv /private/new/calibration.csv
python -B score.py /private/inputs /private/blind /private/new
python -B audit.py /private/inputs /private/blind /private/new
for k in metrics contrasts primary tie_audit
do
  cmp results/$k.csv /private/new/$k.csv
done
~~~

Run without Python optimization so assertions remain active. The two prediction receipts and the frozen input, plan and program hashes should match before scoring. score.py checks fresh arrays against the receipt in the supplied output directory. Compare to the archived receipt separately as above. Numeric-library versions can affect close decisions. The audit reconstructs multiplicities with Counters, checks 840 panel/method combinations, verifies corrections lie between strict and inclusive votes for 120 splits, and exercises the tie bound and parser. The two clean runs matched across prediction digests, calibration, metrics, labels, primary and contrast CSVs. Timing measurements vary.

## Scope and implementation details

* Source validation reads bytes before training. The training path parses only train and dev annotations. It extracts test text using the last delimiter. Source labels and targets are normalized by NFKC, case folding and whitespace. Malformed target quoting in translated files caused the first development-only pass to stop. The parser was repaired before completing training, locking code or scoring. It safely reads literals or separates the last two fields. No evaluation outcomes were available. The stored exclusion positions result from lexical matches against both legacy restaurant corpora. With authorized prior inputs, rerun "python -B source.py audit /private/inputs /private/normalized_jsonl" and compare stdout with overlap.json. Keys without alphanumerics are excluded in dev and test. Train plus dev overlap counts are not additive.
* For each corpus and language the word TF-IDF model uses unigrams and bigrams up to 12,000 features. The character model uses within-word 3–5-grams up to 16,000. Both impose minimum document frequency two and sublinear TF. Each view solves kernel ridge regression on a linear Gram matrix plus 0.5 times identity, without intercept. Columns mark ordinal thresholds reached. Scores are clipped to [0,1] and replaced by a running minimum. Levels never reached in training are zero. Ridge coefficients for threshold fitting exclude training keys with residue zero under seed 71. Vocabulary, IDF and level availability use the full training split. The holdout is an internal tuning sample. One threshold per encoding and feature maximizes native multiset F1 on a grid from 0.05 through 0.60 by 0.05, breaking ties upward. The final coefficients use all training rows. Status indicates explicit versus NULL or blank. It does not predict target strings.
* Word encodings precede character encodings in each prediction tensor. Within each, direct precedes pair and status for ACD, or pair precedes status for ACSA. Views are clipped to seven after projection for the vote. Reference and gold counts remain uncapped. The paired comparison named same takes the maximum of the two direct views. Mixed pairs use one direct and one other view. A single is selected on calibration by multiset and presence micro F1, then file order. Fit-split multiset F1 floored at .05 and raised to the fourth power gives reliability weights. Its threshold ranges from .30 to .70 in .05 steps. Mixed and same comparisons are descriptive.
* Fit assignment uses the first 16 hex digits of SHA-256(seed, null separator, normalized text), modulo five below three. The fusion features are votes and counts per expert, agreement mean and SD, log level, training prevalence logit, word/character first-level logits and disagreement, and training-neighbor logit. The nearest 15 rows use 0.6 word plus 0.4 character cosine similarity to the fourth power, stabilized by 0.01 times the prevalence. The no_prior variant removes only the explicit prevalence feature, no_sparse retains lexical retrieval, and votes_only retains agreement and level. Oracle labels never enter inference. A fixed L2 logistic grid of 0.01, 0.1, 1 and thresholds 0.25 through 0.75 by 0.05 implements the first guard. Calibration is reused for the second guard. An unrestricted failure returns direct, a bounded failure returns uniform. Test-only labels contribute false negatives. Calibration macro uses train-observed labels and test macro expands to the union of train and test.
* Metrics and intervals in the CSV files are fractions. The exact column measures all counts matching in a row. The unique_gold_triples_f1 column changes gold only, collapsing identical normalized target–category–polarity triples. Snapshots have no stable target offsets. The rebuild produces an optional label inventory locally. It is excluded from this public release. Primary zero-width intervals reflect identical outputs. They say nothing about population equivalence. Tiny nonzero values near 1e−16 for five-way averages reflect floating-point rounding.
* Local code and receipt digests record the order of operations, without a public time authority. No comparative scores were consulted before the freeze. The independent arithmetic checks and tie diagnostic are post hoc. No claims are made about prediction latency, human annotation quality or independent language-model pretraining.
