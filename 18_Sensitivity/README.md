# Sensitivity to training overlap in the MobASA panel

The seven primary contrasts use the complete pinned test sets. In this post hoc check, two of the 1,028 opinion-bearing MobASA test rows shared alphanumeric text keys with the corresponding training split. None matched the development split. The two training matches emerged after normalization. No verbatim training text matched a test text. The screening rule applies Unicode NFKC, case folding and alphanumeric filtering. Matches can therefore arise from texts that differ in punctuation, symbols and spacing. They do not establish that a model memorized a post.

We rescored the fixed predictions on the 1,026 retained rows. The five-seed mean gain in category presence F1 against direct ACD changed from 0.889 to 0.890 points. The pointwise 95% bootstrap interval on the reduced set was 0.461 to 1.342 points. The difference against three direct models changed from 0.374 to 0.375 points. No model was trained or selected again. The primary seven-panel family and the times in the cost audit remain unchanged. The second swap-test result is exploratory and has no multiplicity adjustment.

To reproduce this check, use the same authorized inputs as in [12_Transfer](../12_Transfer). Additionally supply train.json and dev.json in a private folder from the [inclusion data directory](https://github.com/JakobFehle/German-ABSA-in-the-Wild/tree/b4b3bc2c89998ef2f35af0969a3cd59c5a12aad5/data/inclusion). Use Python 3.12 with NumPy 2.3.5 from this directory.

~~~bash
python -IB rescore.py /private/seven_panels /private/inclusion /tmp/rescored.csv
cmp sensitivity.csv /tmp/rescored.csv
~~~

The full row rechecks the original means, contrast, swap result and interval. The match counts refer to the original split in both rows. Scores are fractions. Changes and intervals are in points. The analysis retains the within-row seed pairing and uses the resampling settings in the original transfer analysis. Only aggregate values are exported. Credit Gabryszak and Thomas (MobASA, 2022) and Fehle et al. (German ABSA in the Wild, 2025) for their respective sources.
