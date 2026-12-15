# EEG-biomarkers-for-depression-and-anxiety
State-dependent EEG correlates of depression and anxiety  Analysis code for the manuscript: EEG feature extraction, the frozen analysis plan, the functional-connectivity pipeline, and the statistical analyses the paper reports.

# State-dependent EEG correlates of depression and anxiety

Analysis code for the manuscript: EEG feature extraction, the frozen
analysis plan, the functional-connectivity pipeline, and the
statistical analyses the paper reports. The figures are drawn from
the Source Data published with the paper and their rendering scripts
are not part of this release.

## What is here

```
analysis/     feature extraction, functional connectivity and the
              statistical analyses the paper reports
config.py     the two paths the scripts need, and the documented
              participant exclusions
outputs/      derived tables; empty here, see below
```

## Running it

The raw EEG is not public — it is available from the corresponding
author under the governing data agreements, as the paper's Data
availability statement sets out. Everything downstream of feature
extraction can be reproduced without it:

1. Download Source Data from the published paper.
2. Put the sheets in `outputs/` as CSV, keeping the sheet names.
3. Install the dependencies: `pip install -r requirements.txt`
4. Run any analysis, for example
   `python analysis/s83_consolidated.py`.

To re-run feature extraction from raw recordings, set `VNS_DATA_ROOT`
to the directory holding them and run `python analysis/s02_features.py`
first.

## What is not here

Analyses carried out during exploration and not reported in the paper
are not part of this release. `RELEASED.md` lists what was left out
and why.

## Citation

See `CITATION.cff`.

## Licence

MIT, see `LICENSE`.
