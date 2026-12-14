# Headwater Recession Data Product

This package reproduces four recession-analysis figures using lightweight, processed data. The notebook is the workflow entry point. `scripts/` contains its plotting modules, `data/` contains the processed inputs required for reproduction, `results/` contains figures with opaque and transparent backgrounds, and `documentation/` contains the workflow portfolio.

## Reproduce the figures

Open `recession_data_management_workflow.ipynb` from the package root and run all cells in order. The notebook regenerates all four figures in both `results/opaque_background/` and `results/transparent_background/` using the processed data included in this package.

Python dependencies include pandas, NumPy, Matplotlib, SciPy, scikit-learn, and Jupyter. Figures 3 and 4 rerun spatial-holdout random forests and can take several minutes.

## Figures and data versions

- **Figure 1:** New Mexico watershed 08271000, observed runoff in 2017, and alpha = 0.25. Its four panels show the hydrograph and meteorological conditions, ET-adjusted recession, storage–discharge relation, and hydraulic storage over time. The storage integration range of 0.01–100 mm/day is illustrative.
- **Figures 2–4:** The same 471 watersheds (240 West and 231 East) from `data/analysis_471_unified.csv`.
- **Figure 2:** West basins are colored by slope and East basins by snow fraction. Point size represents dynamic storage.
- **Figures 3 and 4:** Random forests were refitted on this unified sample and supersede the earlier 495-row analyses. Budyko deviation uses the same Fu curve as Figure 2.
