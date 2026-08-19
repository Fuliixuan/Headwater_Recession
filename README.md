# CAMELS common-unit recession analysis

Reproducible analysis assets for comparing observed CAMELS-US streamflow with
LSTM-simulated runoff under the same Kirchner-style recession-fitting workflow.
The analysis converts discharge to mm day<sup>−1</sup>, applies the same
recession selection to both sources, estimates recession parameters and a
dynamic-storage range, and maps basin-level differences across the contiguous
United States.

## What is included

- `src/run_recession_analysis.py` — the main analysis and mapping workflow.
- `notebooks/reproduce_analysis.ipynb` — one output-free, cell-by-cell
  reproduction guide covering data placement, loading, fitting, diagnostics,
  and maps.
- `data/derived/` — compact, publication-ready derived tables used to support
  the reported comparison and PCA diagnostics; no raw CAMELS or model input is
  redistributed.
- `figures/` — four key diagnostics and comparison maps.
- `docs/repository-audit.md` — curation record, including material omitted from
  this public release.

## Headline result from the included derived data

Across 485 paired basins, median dynamic storage was 41.53 mm for observations
and 8.32 mm for LSTM output. The median LSTM/observed ratio was 0.20; 69.1% of
basins had lower LSTM storage, and 24.1% were within 10 mm. These are descriptive
results from the saved analysis outputs, not an independent reanalysis.

## Default model result

The accompanying model-evaluation table,
`data/derived/model_evaluation/r0_test_metrics.csv`, records the selected R0
baseline on 671 CAMELS test basins. Its median test NSE is 0.7093 (669 basins
with finite NSE), which is higher than the available R1–R3 overall medians.
The corresponding `test_results.p` is a local input only: it must remain at
`data/raw/lstm/test_results.p` and is deliberately excluded from GitHub.

![Dynamic-storage diagnostics](figures/dynamic_storage_distribution_diagnostics.png)

## Reproduce the analysis

Create an environment with Python 3.10+ and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Download the three public inputs (CAMELS observations, CAMELS topography, and
state boundaries) into the expected local layout:

```bash
python scripts/download_public_inputs.py
```

This downloads a 3.4 GB CAMELS archive, extracts only the 693 observed-flow
files needed by the analysis (about 0.24 GB), and removes the archive unless
`--keep-archive` is supplied. The public inputs are deliberately ignored by
Git; they are too large for a normal GitHub repository.

The workflow needs four inputs that are intentionally not committed:

| Environment variable | Expected content |
| --- | --- |
| `CAMELS_OBS_ROOT` | Root containing daily CAMELS-US observed streamflow files. |
| `CAMELS_TOPO_FILE` | CAMELS topographic attributes file (`camels_topo.txt`). |
| `LSTM_RESULTS_FILE` | Pickled LSTM daily-runoff results with `QObs(mm/d)_sim`. |
| `US_STATES_FILE` | State-boundary GeoJSON for the background map. |

For the notebook, put your own LSTM output at
`data/raw/lstm/test_results.p`. It must unpickle to the structure illustrated
in the notebook's **LSTM input example** section.

Set the locations and run:

```bash
export CAMELS_OBS_ROOT=/path/to/usgs_streamflow
export CAMELS_TOPO_FILE=/path/to/camels_topo.txt
export LSTM_RESULTS_FILE=/path/to/test_results.p
export US_STATES_FILE=/path/to/us-states.json
export KIRCHNER_OUTPUT_DIR=outputs
python src/run_recession_analysis.py
```

The program checks that each required input is configured before loading data.
It writes regenerated tables and figures to `KIRCHNER_OUTPUT_DIR` (default:
`outputs/`), which is ignored by Git.

## Data provenance and scope

This repository contains derived results only. Obtain CAMELS-US streamflow and
attributes from their original distributor, and supply LSTM results only when
you have permission to share and use them. The saved tables have enough fields
to inspect the reported basin-level results, but they do not replace source data
or the original model run.

No licence file is included because release rights were not supplied with the
folder. Add an explicit licence before making this repository public.

## Citation

If you use this repository, cite the associated project/publication and the
CAMELS-US data source. Also cite the recession-analysis method appropriate to
your study (for example, Kirchner's streamflow-recession framework).
