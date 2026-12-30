# Cross-task voting in aspect-based sentiment analysis

**Research artifacts, version 1.0.1 · 30 December 2026**

When two opinions collapse to one category after projection, scoring the presence of the category and scoring the number of occurrences can rank systems differently. This repository provides executable statistical checks and derived aggregate evidence. The example below illustrates the effect on 396 English restaurant sentences from MAMS after an overlap screen.

| Predictor | Presence F1 (%) | Count F1 (%) | Surplus copies |
|---|---:|---:|---:|
| Direct word model | 84.33 | 84.33 | 0 |
| Uniform vote | 84.98 | 81.93 | 67 |
| Bounded correction | 85.03 | 85.03 | 0 |

The voting rule improves category presence over one direct output on six of seven external language-model panels. Five gains and one loss pass a seven-way Holm adjustment. A comparison with three direct outputs narrows the gaps. The primary lexical category tests in six English domains all selected the unmodified vote. These different analyses should be interpreted separately.

## Verify without downloading reviews

Use unoptimized Python 3.12 from the root. These checks require only the standard library. The exact replay takes longer than the arithmetic checks.

~~~bash
python -B verify_release.py
python -B check_results.py
python -B 16_Resources/panel_costs.py /tmp/absa_panel_costs.csv
python -B S2/replay_aggregates.py --output /tmp/absa_exact.csv
~~~

## Evidence and execution

| Directory | Analysis |
|---|---|
| [S2](S2) | Exact tests from paired count histograms and source data for figures |
| [10_Rights](10_Rights) | Reference records and versioned inputs |
| [11_External](11_External) | Word and character models for six M-ABSA domains with linked translations |
| [12_Transfer](12_Transfer) | Seven external panels, three tasks, five recorded seeds each |
| [13_Spanish](13_Spanish) | Review-level contrasts on 850 sentences including 173 empty inputs |
| [14_MAMS](14_MAMS) | English control, corrected presence denominator and original analysis receipt |
| [16_Resources](16_Resources) | Archived timer analysis and same-panel deployment comparisons |
| [17_Paired](17_Paired) | Proposed 30-job experiment with offline CPU checks. GPU runs are pending. |
| [18_Sensitivity](18_Sensitivity) | MobASA results after screening for normalized train–test matches |

See individual protocols for dependencies, exclusions and split logic. Keep the Spanish and MAMS folders together. Each archived hash records file identity. No public preregistration is claimed. The two Spanish analyses share their 677 opinion-bearing sentences. The original experiments used released language-model outputs and new CPU predictors. There are no new Gemma or Llama fine-tuning measurements in this version.

## Access, attribution and citation

This release contains original analysis scripts, version metadata, arithmetic summaries and technical exclusion offsets. It omits review text, per-input model responses, annotation files, model weights, author correspondence and the manuscript. Running the full studies requires authorized inputs under their respective conditions. File access and redistribution rights must be assessed separately. No third-party license is granted by this repository. The text-only overlap masks identify excluded ordinal positions in pinned releases and contain no person or review identifiers.

Credit the original papers and resources listed in [the source register](10_Rights/Versioned_inputs.csv) and [the supporting bibliography](10_Rights/Additional_sources.bib). The initial restaurant analysis uses the [Fehle et al. release](https://github.com/JakobFehle/Fine-Tuning-LLMs-for-ABSA/tree/ccb7736e971c5999a09489de79cdbe1d1b265068) and the sources in the register. For reproducibility, cite this collection by repository URL, full commit and date. The repository owner is the deposit contact. Authorship of the manuscript is determined separately.
