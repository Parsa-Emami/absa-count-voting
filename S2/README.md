# S2. Aggregate statistical replay

Companion to “When repeated labels matter in aspect-based sentiment analysis”. This archive has no review texts, per-input labels, fitted model files or third-party papers. The upstream citations are given in the article. Use this edition for the public statistical replay. The class inventory stays outside the public release.

## Exact probabilities

Unpack to a fresh folder. From that folder, run with Python 3.12 using the standard library only.

    python -B replay_aggregates.py --output verification.csv

The command performs toy exhaustive and symmetry checks, then reconstructs the 176 sentence tests and 176 grouped tests and checks each raw p-value and Holm value against the provided results. Do not run Python with -O. The optional --build mode requires the full privately held working directory and original data. It is unnecessary for this statistical replay.

Each JSON record in paired_histograms.json.gz contains a dataset name, task, metric, unit, comparator and frequency table. Each bin is [reference TP, reference denominator, candidate TP, candidate denominator, frequency]. A denominator is the sum of predicted and gold event counts. The exact test in Supplement S1 uses discrete convolution to evaluate all equally likely unit swaps, ignoring zero increments. It tests exchangeability of paired outputs. Identical normalized German texts are combined as a proxy. The English grouped analysis uses 90 verified review identifiers.

## Results and plotting

primary_scores.csv holds all 460 configuration records including nonprimary split seeds. Its micro_f1 column scores presence, multiset_micro_f1 counts occurrences, and macro_f1 scores label presence across the full label space. Scores are fractions in that file. For exact176.csv, raw and adjusted probabilities are unit fractions, gains are points, and the exact numerator and denominator columns are large integers. Read those columns as strings or arbitrary-precision integers.

primary_grouped_ci.csv contains primary pointwise intervals (20,000 draws, seed 12630). five_split_contrasts.csv contains separate paired means over five fixed partitions and the 64-contrast adjustment, with its own independent bootstrap stream for the primary split. Only primary_grouped_ci.csv supplies the main article intervals. prefix_sensitivity.csv uses a different grouping and its own four comparisons. correction_vs_vote.csv evaluates the selected procedure against the vote rather than the single reference. See S1 for interpretation.

subsets.csv is the complete post-hoc count-vote enumeration. budgets.csv summarizes target-only, mixed and transfer-only panels. Compare k=3 for ACSA and k=2 for ACD to match the available target budget. occurrences.csv contains counts for first and excess events and F1 on a 0–100 scale. changes.csv and parser.csv contain aggregate diagnostic values.

To redraw both article figures, install NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8 and run the following command.

    python -B plot.py figures

This numerical replay verifies distribution arithmetic conditional on the stored sufficient statistics. It does not regenerate model responses, resample the bootstrap from the raw reviews or validate the origin of the model predictions. The original input text remains subject to the originating distribution terms.
