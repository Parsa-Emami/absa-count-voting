# What the archived timers measure

This is a secondary, descriptive audit of the exact 105 configurations used in the seven-panel analysis. [Cross](https://github.com/JakobFehle/Cross-lingual-Transfer-Strategies-for-ABSA/tree/36d9653a85bfe569f8db61b9a70e9f072e78ccb2) used Gemma 3 4B IT for five restaurant corpora. [Wild](https://github.com/JakobFehle/German-ABSA-in-the-Wild/tree/b4b3bc2c89998ef2f35af0969a3cd59c5a12aad5) used base Llama 3.1 8B on two mobility panels. Both include direct category prediction (ACD), category and polarity (ACSA), and target, category and polarity (TASD), each with five seeds. All numbers in the CSVs come from recorded runs or arithmetic on those values. No new model was fitted for this audit.

| Archive | Runs | Training timer sum, h | Median minutes | Generation loop, h |
|---|---:|---:|---:|---:|
| Cross | 75 | 101.1001 | 87.89 | Unreported |
| Wild | 30 | 86.9953 | 152.96 | 14.7246 |

Cross records trainer construction and training. Wild records training alone. Its generation loop includes transfers, model calls and decoding. Tokenization, metric calculation and model startup fall outside this measure. The 8B peak reserved memory counter ranges from 8.844 to 12.846 GiB. A reservation does not measure total accelerator memory. The sources have different domains, epoch counts, output limits, hardware information and timer definitions. There is no valid inference about comparative model speed or price from these archive totals. No invoice, common hardware, actual token totals or energy trace is available. An unreported measurement stays blank.

## Reproducible calculations

Run from this directory. For an offline check using the derived tables, use Python 3.12.

~~~bash
python -B panel_costs.py /tmp/panel_costs.csv
cmp results/panel_costs.csv /tmp/panel_costs.csv
~~~

With authorized configuration files in a private directory, the following re-creates the archival tables. Each file must have its original relative path under cross or wild. Add the optional flag --fetch-configs to acquire the small JSON metadata files from their pinned URLs, subject to source terms. To check the corresponding row counts and file hashes, add --predictions followed by the authorized input root of the seven-panel study. Keep all inputs out of version control.

~~~bash
python -B resources.py /private/configs /private/summary
cmp results/archive_summary.csv /private/summary/archive_summary.csv
cmp results/archived_runs.csv /private/summary/archived_runs.csv
~~~

Each five-seed rotation defines one hypothetical standalone ensemble. For mixed tasks, sum the three recorded timers from the same seed. For a same-task ensemble, sum ACD times over the seed and its two circular successors. Divide the five-seed mean of the first sums by the five-seed mean of the second. This equals the total over all three tasks divided by three times the ACD total. The overlapping rotations are alternative deployments. Adding their charges would double-count shared models. The final two columns report F1 changes in points, linked to the same seed-level design, and do not imply causal effects. A relative cost requires the additional assumption of equal unit pricing and resource allocation within a panel.

Source code paths and immutable revisions are listed in source_pins.csv. Configuration metadata, prediction hashes and folder listing checks appear in config_pins.csv. Source papers and attribution are in the version register and bibliography one level up in 10_Rights.
