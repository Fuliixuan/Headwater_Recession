"""Create paired RF-importance and Spearman-correlation figures for static basin attributes."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/analysis_471_unified.csv"
OUT = ROOT / "results/opaque_background"
REGIONS = ("West", "All basin", "East")
COLORS = {"West": "#BD9987", "All basin": "#528096", "East": "#87ABBD"}
PALETTES = [
    {"groups": {"West": "#E9C46A", "All basin": "#2A9D8F", "East": "#264653"},
     "cmap": ("#457B9D", "#F7F7F7", "#E63946")},
    {"groups": {"West": "#F4A261", "All basin": "#6D597A", "East": "#1D3557"},
     "cmap": ("#3A86FF", "#F7F7F7", "#FF006E")},
    {"groups": {"West": "#A8DADC", "All basin": "#457B9D", "East": "#1D3557"},
     "cmap": ("#006D77", "#F7F7F7", "#E76F51")},
    {"groups": {"West": "#F7CAD0", "All basin": "#84A59D", "East": "#2B2D42"},
     "cmap": ("#3D5A80", "#F7F7F7", "#EE6C4D")},
    {"groups": {"West": "#FFD6A5", "All basin": "#588157", "East": "#1B263B"},
     "cmap": ("#0077B6", "#F7F7F7", "#D00000")},
]
RESULTS = {}
FEATURES = [
    "basin_area_km2", "climate_aridity_hargreaves", "soil_awc_cm_cm",
    "soil_sand_pct", "soil_silt_pct", "soil_clay_pct", "root_depth_cm",
    "tree_canopy_pct", "geol_log10_permeability_m2", "frac_grass",
    "frac_shrub", "frac_decid", "frac_conif", "elev_mean_m", "slope_mean_deg",
]
LABELS = {
    "basin_area_km2": "Basin area", "climate_aridity_hargreaves": "Aridity",
    "soil_awc_cm_cm": "Soil AWC", "soil_sand_pct": "Sand", "soil_silt_pct": "Silt",
    "soil_clay_pct": "Clay", "root_depth_cm": "Root depth", "tree_canopy_pct": "Tree canopy",
    "geol_log10_permeability_m2": "Rock permeability", "frac_grass": "Grass",
    "frac_shrub": "Shrub", "frac_decid": "Deciduous forest", "frac_conif": "Conifer forest",
    "elev_mean_m": "Elevation", "slope_mean_deg": "Slope", "ln_a_w": "ln(a)", "b_average_w": "b_av",
    "snow_fraction_matched_budyko_years": "Snow fraction",
}


def fdr_bh(p_values):
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    ranked = np.argsort(p[valid])
    ordered = p[valid][ranked]
    adjusted = np.minimum.accumulate((ordered * ordered.size / np.arange(1, ordered.size + 1))[::-1])[::-1]
    restored = np.empty_like(ordered)
    restored[ranked] = np.minimum(adjusted, 1)
    out[valid] = restored
    return out


def subset(frame, region):
    return frame if region == "All basin" else frame[frame.region.eq(region)]


def analyze(frame, target, log_target=False, features=FEATURES):
    results, correlations = {}, {}
    for region in REGIONS:
        data = subset(frame, region).replace([np.inf, -np.inf], np.nan).dropna(subset=[target]).copy()
        y = np.log10(data[target]) if log_target else data[target]
        spatial_groups = (np.floor((data.longitude + 180) / 4).astype(int).astype(str) + "_" +
                          np.floor((data.latitude + 90) / 4).astype(int).astype(str))
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42).split(data, groups=spatial_groups))
        model = make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features=.8, random_state=42, n_jobs=1))
        model.fit(data.iloc[train][features], y.iloc[train])
        importance = permutation_importance(
            model, data.iloc[test][features], y.iloc[test], n_repeats=10,
            scoring="neg_mean_absolute_error", random_state=42, n_jobs=1,
        )
        results[region] = pd.Series(importance.importances_mean, index=features)

        rows = []
        for feature in features:
            pair = data[[feature, target]].dropna()
            rho, p = spearmanr(pair[feature], pair[target])
            rows.append((feature, rho, p))
        corr = pd.DataFrame(rows, columns=["feature", "rho", "p"]).set_index("feature")
        corr["q_fdr"] = fdr_bh(corr.p)
        correlations[region] = corr
    return pd.DataFrame(results), correlations


def plot(target, filename, panel_title, log_target=False, colors=COLORS, features=FEATURES,
         cmap_colors=("#3D3F6A", "#F7F7F7", "#E07A3A"), transparent=False, legend_fontsize=25):
    cache_key = (target, log_target, tuple(features))
    if cache_key not in RESULTS:
        source = pd.read_csv(DATA, dtype={"basin_id": str})
        source["basin_id"] = source["basin_id"].str.zfill(8)
        RESULTS[cache_key] = analyze(source, target, log_target, features)
    importance, correlations = RESULTS[cache_key]
    # Relative shares: negative held-out permutation importances are non-informative.
    importance = importance.clip(lower=0).div(importance.clip(lower=0).sum(axis=0), axis=1)
    # Ascending in data coordinates places the largest All-basin importance at the top.
    order = importance["All basin"].sort_values(ascending=True).index.tolist()
    importance = importance.loc[order]
    rho = pd.DataFrame({region: correlations[region].loc[order, "rho"] for region in REGIONS})
    significant = pd.DataFrame({region: correlations[region].loc[order, "q_fdr"] < .05 for region in REGIONS})
    heat = rho.where(significant)

    fig, (ax_bar, ax_heat) = plt.subplots(
        1, 2, figsize=(14, 10.5), sharey=True,
        gridspec_kw={"width_ratios": [1.35, 1]}, constrained_layout=True,
    )
    y = np.arange(len(order))
    height = .28
    for i, region in enumerate(REGIONS):
        ax_bar.barh(y + (1 - i) * height, importance[region], height=height,
                    color=colors[region], label=region)
    text_pad = max(.001, importance.abs().to_numpy().max() * .012)
    for row, feature in enumerate(order):
        value = importance.loc[feature, "All basin"]
        ax_bar.text(max(value, 0) + text_pad, row, LABELS[feature], va="center", ha="left",
                    fontsize=15.5, fontweight="bold", fontstretch="expanded")
    ax_bar.axvline(0, color="0.25", lw=.8)
    ax_bar.set(yticks=y, yticklabels=[], xlabel="Relative permutation importance (within region)")
    ax_bar.set_title("a) Random forest feature importance", fontsize=16)
    ax_bar.xaxis.label.set_size(15)
    ax_bar.set_xlim(right=max(importance.max().max(), 0) + .003)
    ax_bar.grid(axis="x", color="0.9", lw=.7)
    ax_bar.set_axisbelow(True)
    ax_bar.legend(frameon=False, loc="lower right", fontsize=legend_fontsize)
    ax_bar.tick_params(axis="x", labelsize=14)

    cmap = LinearSegmentedColormap.from_list(
        "spearman", cmap_colors, N=256,
    )
    cmap.set_bad("white")
    vmax = max(.1, np.nanmax(np.abs(heat.to_numpy())))
    image = ax_heat.imshow(heat.to_numpy(), aspect="auto", origin="lower", cmap=cmap,
                           norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
    for row, feature in enumerate(order):
        for col, region in enumerate(REGIONS):
            value = rho.loc[feature, region]
            if not significant.loc[feature, region]:
                text_color = "0.55"
            else:
                text_color = "white" if abs(value) > .50 else "0.15"
            ax_heat.text(col, row, f"{value:.2f}", ha="center", va="center",
                         color=text_color, fontsize=15.5)
    for row in np.arange(len(order) + 1) - .5:
        ax_heat.axhline(row, color="0.2", lw=.45)
    for col in np.arange(len(REGIONS) + 1) - .5:
        ax_heat.axvline(col, color="0.2", lw=.45)
    ax_heat.set(xticks=np.arange(len(REGIONS)), xticklabels=REGIONS,
                yticks=y, yticklabels=[LABELS[x] for x in order])
    ax_heat.set_title("b) Spearman correlation", fontsize=16)
    ax_heat.tick_params(axis="y", labelsize=14)
    ax_heat.tick_params(axis="x", labelsize=15)
    ax_bar.tick_params(axis="y", labelleft=False)
    colorbar = fig.colorbar(image, ax=ax_heat, pad=.04)
    colorbar.set_label("Spearman ρ (white: FDR-adjusted p ≥ 0.05)", fontsize=17)
    colorbar.ax.tick_params(labelsize=17)
    fig.suptitle(panel_title, fontsize=18, y=1.055)
    OUT.mkdir(exist_ok=True)
    destination = ROOT / "results" / ("transparent_background" if transparent else "opaque_background")
    destination.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination / filename.replace("_transparent", ""), dpi=300, facecolor="none" if transparent else "white",
                transparent=transparent, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    analysis_features = FEATURES + ["ln_a_w", "b_average_w", "snow_fraction_matched_budyko_years"]
    plot("deviation_et", "Figure_3_RF_Spearman_Budyko_Deviation.png", "Static and recession controls of Budyko deviation", features=analysis_features, legend_fontsize=15)
    plot("sh_qmin_to_q99_mm_w", "Figure_4_RF_Spearman_Dynamic_Storage.png", "Static and recession controls of dynamic storage range", log_target=True, features=analysis_features, legend_fontsize=15)
    plot("deviation_et", "Figure_3_RF_Spearman_Budyko_Deviation_transparent.png", "Static and recession controls of Budyko deviation", features=analysis_features, transparent=True, legend_fontsize=15)
    plot("sh_qmin_to_q99_mm_w", "Figure_4_RF_Spearman_Dynamic_Storage_transparent.png", "Static and recession controls of dynamic storage range", log_target=True, features=analysis_features, transparent=True, legend_fontsize=15)
