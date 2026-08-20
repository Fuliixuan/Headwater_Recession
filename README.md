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
- `data/raw/` — the 674 CAMELS-US observed-flow files used by the workflow,
  `camels_topo.txt`, a state-boundary GeoJSON, and the selected R0 LSTM result.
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
The corresponding `test_results.p` is included at
`data/raw/lstm/test_results.p`, so the notebook can run after installing the
dependencies.

### Optional R2 (Snow17/RAIM) comparison

`data/raw/lstm/test_results_R2_seed42.p` is also included as an optional
comparison result. R2 retains the standard meteorological inputs and adds the
Snow17/RAIM-derived `raim_mm_day` and `raim_minus_prcp_mm_day` inputs; this
allows the same recession workflow to compare the R0 baseline with a model
that has the RAIM augmentation. It is the seed-42, 671-basin locked-test
result (median NSE: 0.7072). To run the notebook with R2 instead, change
`LSTM_RESULTS_FILE` in its configuration cell to this filename.

For the RAIM/Snow17 feature-generation workflow, model configurations, and
the broader experiment context, see
[Fuliixuan/RAIM_LSTM](https://github.com/Fuliixuan/RAIM_LSTM).

![Dynamic-storage diagnostics](figures/dynamic_storage_distribution_diagnostics.png)

## Reproduce the analysis

Create an environment with Python 3.10+ and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The repository already includes the inputs required by the notebook. To refresh
the three public inputs (CAMELS observations, CAMELS topography, and state
boundaries) from their sources, run:

```bash
python scripts/download_public_inputs.py
```

This downloads a 3.4 GB CAMELS archive, extracts only the 674 observed-flow
files needed by the analysis (about 0.24 GB), and removes the archive unless
`--keep-archive` is supplied.

The notebook uses these bundled inputs:

| Environment variable | Expected content |
| --- | --- |
| `CAMELS_OBS_ROOT` | Root containing daily CAMELS-US observed streamflow files. |
| `CAMELS_TOPO_FILE` | CAMELS topographic attributes file (`camels_topo.txt`). |
| `LSTM_RESULTS_FILE` | Pickled LSTM daily-runoff results with `QObs(mm/d)_sim`. |
| `US_STATES_FILE` | State-boundary GeoJSON for the background map. |

The bundled R0 LSTM output must unpickle to the structure illustrated in the
notebook's **LSTM input example** section. Replace it only if you intentionally
want to reproduce a different model run.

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

This repository contains the CAMELS-US observed-flow subset used by the
workflow, its topographic attributes, a state-boundary GeoJSON, the selected
R0 model result, and derived results. Cite CAMELS-US when using the data; the
saved tables support inspection of the reported basin-level results but do not
replace the original model-training workflow.

No licence file is included because release rights were not supplied with the
folder. Add an explicit licence before making this repository public.

## Citation

If you use this repository, cite the associated project/publication and the
CAMELS-US data source. Also cite the recession-analysis method appropriate to
your study (for example, Kirchner's streamflow-recession framework).
