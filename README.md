# State-dependent EEG biomarkers of depression and anxiety

Analysis code for:

> **State-dependent novel electrophysiological biomarkers of depression
> and anxiety identified with neuromodulation by transcutaneous
> cervical vagus nerve stimulation**
> Hyun-Jee Sarah Han, Heehun Jeong, Yunjeong Choi, Hakseung Kim,
> Byung C. Yoon, Dong-Joo Kim
> *(manuscript under review — citation and DOI to follow)*

Nap EEG was recorded across wakefulness, N1, N2, N3 and REM sleep in
156 adults reporting anxiety or depressive symptoms, across 711 study
visits of a longitudinal transcutaneous cervical vagus nerve
stimulation (tcVNS) programme. This repository holds the code that
turns those recordings into the features, models and statistics the
paper reports.

## What is here

```
analysis/     EEG feature extraction, the functional-connectivity
              pipeline, and every statistical analysis in the paper
config.py     the two paths the scripts need, and the participant
              exclusions documented in the Methods
outputs/      derived tables (empty — see "Running it")
figstyle.py   plotting style; needed only by s57_clinical_arms.py
```

| script | what it does |
|---|---|
| `analysis/s02_features.py` | band power, ratios, log right–left asymmetries, complexity, magnitude and imaginary coherence, per session × block × vigilance state |
| `analysis/s41_extended_connectivity.py` | debiased wPLI, phase slope index, Tort phase–amplitude coupling, and graph metrics (node strength, Onnela clustering, global efficiency) |
| `analysis/s112_spindle_sw_features.py` | spindle and slow-wave detection, and their morphology |
| `analysis/s25_program.py` | the frozen analysis plan: the 269-feature severity screen across four vigilance states and both symptom scales |
| `analysis/s83_consolidated.py` | mixed-effects marker panel, between/within-person decomposition, and the marker × vigilance-state interactions |
| `analysis/s54_prognostic_partial.py` | baseline EEG against subsequent symptom change, with partial correlations |
| `analysis/s88_eeg_symptom_link.py` | acute stimulation-related change against symptom change at the next visit |
| `analysis/s79_engagement.py` | within-session cortical change from baseline to stimulation |
| `analysis/s84_aperiodic_by_severity.py` | aperiodic exponent and offset across blocks |
| `analysis/s116_n2_anxiety.py` | N2 frontal alpha asymmetry: permutation, bootstrap and leave-one-participant-out |
| `analysis/s117_arm_contrast_screen.py` | every feature screened for a difference between stimulated and unstimulated sessions |
| `analysis/s57_clinical_arms.py` | session-level clinical contrasts between conditions |

## Running it

Raw EEG is not public. It is available from the corresponding author
under the governing data agreements, as the paper's Data availability
statement sets out. Everything downstream of feature extraction can be
reproduced without it:

```bash
pip install -r requirements.txt
```

1. Download Source Data from the published paper.
2. Save each sheet into `outputs/` as CSV, keeping the sheet names.
3. Run any analysis, for example:

```bash
python analysis/s83_consolidated.py
```

To re-run feature extraction from raw recordings, point
`VNS_DATA_ROOT` at them first:

```bash
set VNS_DATA_ROOT=D:\path\to\recordings
python analysis/s02_features.py
```

Scripts write their tables to `outputs/`, which later scripts read, so
run them in the order of the table above if starting from scratch.

## Notes on reproducibility

- Inference is permutation-based throughout, with the participant as
  the resampling unit. Seeds are fixed in each script, so a re-run
  reproduces the published values exactly.
- Benjamini–Hochberg correction is applied within feature family,
  vigilance state and analysis, as described in the Methods.
- The participant exclusions in `config.py` are the ones stated in the
  Methods. Changing them changes the published numbers.

## What is not here

Only the analyses the paper reports are released. Exploratory work —
a multiverse analysis, a specification curve, a wider feature screen —
is not included, and neither are the figure-rendering scripts;
figures are drawn from the published Source Data. `RELEASED.md` lists
what was left out and why.

## Citation

See `CITATION.cff`. Please cite the paper rather than this
repository alone.

## Licence

MIT — see `LICENSE`.
