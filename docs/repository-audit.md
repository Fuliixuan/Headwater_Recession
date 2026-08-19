# Repository curation audit

## Publication structure

The original flat folder mixed development notebooks, evolving scripts, raw
intermediate tables, and many near-duplicate figures. This release keeps one
canonical implementation (`src/run_recession_analysis.py`), the compact derived
tables needed to inspect results, and four figures that communicate the main
comparison.

## Omitted from the public repository

These files remain untouched in the source folder but are deliberately excluded
from this curated repository.

| Original material | Reason |
| --- | --- |
| `KirchnerJune.ipynb` and `CAMELS_common_unit_recession_analysis.ipynb` | Their notebook cell source is identical; keep neither when the maintained Python workflow is the canonical implementation. |
| `KirchnerJune.py` | Earlier non-mapping export, superseded by the mapping workflow. |
| `KirchnerJune_debug.ipynb` and `KirchnerJune_debug.py` | Debugging variants; they include diagnostic behavior rather than a stable public entry point. |
| `KirchnerJune_maps.ipynb` | Development notebook superseded by the portable Python workflow. Its outputs also inflate repository history. |
| `camels_lstm_dS_mm_map.png` | Byte-identical to `camels_lstm_dS_mm.png`. |
| `camels_observed_dS_mm_map.png` | Byte-identical to `camels_observed_dS_mm.png`. |
| `output.png`, `dist_lna.png`, legacy `map_*.png`, and `map_fS_*.png` | Exploratory/legacy plots. The public release retains only figures that directly support the central observed–LSTM comparison. |
| `kirchner_camels_results*.csv`, `BFh_result.csv`, and `dynamic_storage_bfi_comparison.csv` | Earlier or narrower intermediate result tables. The retained `dynamic_storage_bfi_comparison_unit_safe.csv` is the richest unit-explicit comparison table. |

## Kept result tables

- `dynamic_storage_bfi_comparison_unit_safe.csv`: complete unit-explicit paired comparison.
- `dynamic_storage_paired_basin_diagnostics.csv`: storage-focused basin diagnostics.
- `dynamic_storage_distribution_summary.csv` and
  `dynamic_storage_difference_categories.csv`: compact headline summaries.
- PCA score/loading tables: supporting dimensionality-reduction diagnostics.
- `model_evaluation/r0_test_metrics.csv`: R0 locked-test NSE, KGE, and RMSE
  for the 671-basin model input used locally by the notebook.

## Required pre-publication decisions

1. Confirm that the LSTM predictions and all derived values may be distributed.
2. Add a licence selected by the rights holder.
3. Add the project's preferred scholarly citation, author list, and archived
   release DOI if available.
