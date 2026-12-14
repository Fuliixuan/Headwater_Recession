"""Reproduce the original 2×2 Wlostowski diagnostic for the selected basin."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ndtr

root = Path(__file__).resolve().parent.parent
data = root / 'data'
opaque = root / 'results/opaque_background'
transparent_dir = root / 'results/transparent_background'
for folder in (opaque, transparent_dir): folder.mkdir(parents=True, exist_ok=True)

def table(name):
    d = pd.read_csv(data / name, dtype={'gauge_id': str, 'basin_id': str})
    for col in ('date',):
        if col in d: d[col] = pd.to_datetime(d[col])
    return d

epsilon_daily_w = table('epsilon_daily_08271000.csv')
epsilon_bins_w = table('epsilon_bins_08271000.csv')
fit_curve_w = table('epsilon_fit_curve_08271000.csv')
fit_final_w = table('epsilon_fit_08271000.csv')
etr = table('gridmet_etr_08271000.csv')
et_scale = table('et_scale_08271000.csv')
daily = table('daily_runoff_precip_swe_2012_2020.csv')
daily_long_w = daily.rename(columns={'basin_id':'gauge_id','observed_qobs_mm_day':'Q_mm_day'})
daily_long_w['source'] = 'Observed'
source_colors = {'Observed':'#2166ac'}
candidate_group = 'good'

def fit_row_w(gauge_id, source):
    rows = fit_final_w[(fit_final_w.gauge_id == gauge_id) & (fit_final_w.source == source) & (fit_final_w.alpha == 0.25)]
    if len(rows) != 1: raise ValueError(f'Expected one fit for {gauge_id}, got {len(rows)}')
    return rows.iloc[0]

def b_of_q_w(q, row):
    return row.b_low_w + (row.b_high_w-row.b_low_w)*ndtr((np.log(q)-np.log(row.q_bar_mm_day_w))/row.ln_sigma_w)

def figure_inputs_w(gauge_id, source, year):
    def selected(frame):
        return frame[(frame.gauge_id == gauge_id) & (frame.source == source) & (frame.alpha == .25)].copy()
    eps, bins, curve = (selected(t) for t in (epsilon_daily_w, epsilon_bins_w, fit_curve_w))
    q = daily_long_w[(daily_long_w.gauge_id == gauge_id) & (daily_long_w.date.dt.year == year)].copy()
    forcing = daily[(daily.basin_id == gauge_id) & (daily.date.dt.year == year)][['date','prcp_mm_day','swe_mm']]
    met = forcing.merge(etr[etr.gauge_id == gauge_id][['date','etr_mm_day']],on='date',validate='one_to_one')
    scale = et_scale.loc[et_scale.gauge_id == gauge_id,'et_scale'].iloc[0]
    met['ETa_mm_day'] = scale * met.etr_mm_day
    if any(x.empty for x in (eps,bins,curve,q,met)): raise ValueError(f'Missing data for {gauge_id}')
    return eps,bins,curve.sort_values('Q_mm_day'),q,met

def plot(basin):
    # Figure 2 analogue: selected rank-2 basin
    gid = basin
    src = 'Observed'
    year = 2017

    # ---- visual controls: adjust only here --------------------------------------
    q_visual_fraction = 0.5
    p_visual_scale = 0.02
    p_top_fraction = 0.25
    eta_axis_max = 2.0
    # ------------------------------------------------------------------------------

    eps, bins, curve, daily, met = figure_inputs_w(
        gid, src, year
    )

    row = fit_row_w(gid, src)
    # -------------------------------------------------------------------------
    # Illustration only: re-integrate fitted S_h(Q) over 0.01--100 mm/day.
    # This is not used in the CONUS statistics or Obs--LSTM ranking.
    # -------------------------------------------------------------------------
    q_integral_low = 0.01
    q_integral_high = 100.0
    n_integral_points = 4000

    q_illustration = np.geomspace(
        q_integral_low,
        q_integral_high,
        n_integral_points
    )

    b_illustration = b_of_q_w(q_illustration, row)

    epsilon_illustration = np.exp(
        row.ln_a_w
        + b_illustration * (
            np.log(q_illustration)
            - np.log(row.q_bar_mm_day_w)
        )
    )

    g_illustration = epsilon_illustration / q_illustration

    sh_illustration = np.r_[
        0.0,
        np.cumsum(
            0.5
            * (
                1 / g_illustration[1:]
                + 1 / g_illustration[:-1]
            )
            * np.diff(q_illustration)
        )
    ]

    # 对全时段 Q(t) 映射，再以全时段中位数中心化；
    # 所以 2017 年高流量日只要 Q <= 100 就不会断线。
    daily_all = daily_long_w.loc[
        daily_long_w.gauge_id.eq(gid)
        & daily_long_w.source.eq(src)
    ].copy()

    daily_all['sh_mm_w'] = np.nan

    valid_q = (
        daily_all.Q_mm_day.gt(0)
        & daily_all.Q_mm_day.le(q_integral_high)
    )

    daily_all.loc[valid_q, 'sh_mm_w'] = np.interp(
        daily_all.loc[valid_q, 'Q_mm_day'],
        q_illustration,
        sh_illustration
    )

    daily_all['sh_mm_w'] = (
        daily_all.sh_mm_w
        - daily_all.sh_mm_w.median()
    )

    # 覆盖原始 Qmin--Q99 的曲线与日尺度 storage，仅供本示意图使用。
    sh_curve = pd.DataFrame({
        'Q_mm_day': q_illustration,
        'sh_mm_w': sh_illustration
    })

    sh_daily = daily_all.loc[
        daily_all.date.dt.year.eq(year)
    ].copy()

    rec = eps.loc[eps.date.dt.year.eq(year)].copy()

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 8),
        constrained_layout=True
    )
    a, b, c, d = axes.ravel()

    # ============================================================================
    # (a) Hydrograph, P, SWE, and ETa
    # ============================================================================

    q_actual = daily.Q_mm_day.where(daily.Q_mm_day.gt(0))
    q_recession = rec.Q_mm_day.where(rec.Q_mm_day.gt(0))

    a.plot(
        daily.date,
        q_actual,
        color=source_colors[src],
        lw=1.15,
        label='Q'
    )

    a.scatter(
        rec.date,
        q_recession,
        s=16,
        color='crimson',
        zorder=4,
        label='recession point'
    )

    # Q 位于面板底部 q_visual_fraction 的高度范围内
    q_positive = pd.concat([
        q_actual.dropna(),
        q_recession.dropna()
    ])

    log_q_low = np.log10(q_positive.min())
    log_q_high = np.log10(q_positive.max())
    log_q_span = max(log_q_high - log_q_low, 0.25)

    q_axis_bottom = log_q_low - 0.05 * log_q_span
    q_axis_top = q_axis_bottom + log_q_span / q_visual_fraction

    a.set_yscale('log')
    a.set_ylim(
        10 ** q_axis_bottom,
        10 ** q_axis_top
    )

    # ---- visible right axis: ETa only ------------------------------------------
    eta = a.twinx()

    eta_axis_top = eta_axis_max * (
        1 - q_visual_fraction
    ) / q_visual_fraction

    eta.scatter(
        met.date,
        -met.ETa_mm_day,
        s=4,
        color='darkorange',
        zorder=4,
        label=r'$ET_a$'
    )

    eta.set_ylim(-eta_axis_max, eta_axis_top)

    eta_ticks = np.linspace(0, eta_axis_max, 5)
    eta.set_yticks(-eta_ticks)
    eta.set_yticklabels([f'{value:g}' for value in eta_ticks])
    eta.set_ylabel(r'$ET_a$ [mm day$^{-1}$]')

    # ---- hidden precipitation axis ---------------------------------------------
    p = a.twinx()

    p_max = p_visual_scale * met.prcp_mm_day.max()

    if p_max > 0:
        p.set_ylim(-p_max / p_top_fraction, 0)

    p.bar(
        met.date,
        -p_visual_scale * met.prcp_mm_day,
        width=1,
        color='steelblue',
        alpha=.25,
        label='P (visual scale)',
        zorder=1
    )

    p.set_yticks([])
    p.set_ylabel('')
    p.spines['right'].set_visible(False)
    p.patch.set_visible(False)

    p.set_zorder(a.get_zorder() - 1)
    a.patch.set_visible(False)

    # ---- hidden SWE axis: gray line and semi-transparent fill -----------------
    s = a.twinx()
    s.spines.right.set_position(('axes', 1.11))

    f0 = (log_q_low - q_axis_bottom) / (q_axis_top - q_axis_bottom)
    f1 = (log_q_high - q_axis_bottom) / (q_axis_top - q_axis_bottom)

    swe_max = met.swe_mm.max()

    if swe_max > 0 and f1 > f0:
        s.set_ylim(
            -f0 / (f1 - f0) * swe_max,
            (1 - f0) / (f1 - f0) * swe_max
        )

    s.fill_between(
        met.date,
        0,
        met.swe_mm,
        color='0.55',
        alpha=.22,
        linewidth=0,
        zorder=1
    )

    s.plot(
        met.date,
        met.swe_mm,
        color='0.30',
        lw=1.0,
        label='SWE',
        zorder=3
    )

    s.set_yticks([])
    s.set_ylabel('')
    s.spines['right'].set_visible(False)
    s.patch.set_visible(False)

    a.set(
        title='(a) Hydrograph, precipitation, SWE, and ETa',
        xlabel='Date',
        ylabel=r'$Q$ [mm day$^{-1}$]'
    )
    a.grid(alpha=.20)

    # Single-column legend at upper right
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = eta.get_legend_handles_labels()
    h3, l3 = p.get_legend_handles_labels()
    h4, l4 = s.get_legend_handles_labels()

    a.legend(
        h1 + h2 + h3 + h4,
        l1 + l2 + l3 + l4,
        loc='upper right',
        frameon=False,
        ncol=1,
        fontsize=8
    )

    # ============================================================================
    # (b) ET-adjusted recession plot
    # ============================================================================

    b.scatter(
        np.log10(eps.Q_mm_day),
        np.log10(eps.epsilon_mm_day2),
        s=4,
        color='.5',
        alpha=.12,
        label='daily'
    )

    bin_log_eps = np.log10(bins.epsilon_bin_mm_day2)

    bin_lower_error = (
        bin_log_eps
        - np.log10(
            (bins.epsilon_bin_mm_day2 - bins.epsilon_se_mm_day2)
            .clip(lower=1e-12)
        )
    )

    bin_upper_error = (
        np.log10(bins.epsilon_bin_mm_day2 + bins.epsilon_se_mm_day2)
        - bin_log_eps
    )

    b.errorbar(
        np.log10(bins.q_bin_mm_day),
        bin_log_eps,
        yerr=[bin_lower_error, bin_upper_error],
        fmt='s',
        ms=4,
        capsize=3,
        color='crimson',
        label='bins ± SE'
    )

    b.plot(
        np.log10(curve.Q_mm_day),
        np.log10(curve.epsilon_fit_mm_day2_w),
        color='black',
        lw=1.6,
        label='fit'
    )

    b.set(
        title='(b) ET-adjusted recession plot',
        xlabel=r'$\log_{10}Q$',
        ylabel=r'$\log_{10}\epsilon$'
    )
    b.legend(ncol=1, frameon=False)
    b.grid(alpha=.20)

    # ============================================================================
    # (c) Hydraulic storage--discharge relation
    # ============================================================================

    c.plot(
        sh_curve.sh_mm_w,
        sh_curve.Q_mm_day,
        color=source_colors[src],
        lw=1.8
    )

    formula = (
        rf'$\epsilon={row.a_w:.3g}(Q/{row.q_bar_mm_day_w:.3g})^{{b(Q)}}$'
        '\n'
        rf'$b(Q)={row.b_low_w:.2f}+({row.b_high_w:.2f}-{row.b_low_w:.2f})'
        rf'\Phi[(\ln Q-\ln {row.q_bar_mm_day_w:.3g})/{row.ln_sigma_w:.3g}]$'
        '\n'
        rf'$s_h(Q)=\int q/[{row.a_w:.3g}'
        rf'(q/{row.q_bar_mm_day_w:.3g})^{{b(q)}}]\,dq$'
    )

    c.text(
        .03,
        .97,
        formula,
        transform=c.transAxes,
        va='top',
        fontsize=7.2,
        bbox=dict(facecolor='white', alpha=.85, edgecolor='none')
    )

    c.set(
        yscale='log',
        title='(c) Hydraulic storage--discharge relation',
        xlabel=r'$s_h$ [mm]',
        ylabel=r'$Q$ [mm day$^{-1}$]'
    )
    c.grid(alpha=.20)

    # ============================================================================
    # (d) Hydraulic storage through time
    # ============================================================================

    d.plot(
        sh_daily.date,
        sh_daily.sh_mm_w,
        color=source_colors[src],
        lw=1.1
    )

    sh_top = sh_daily.sh_mm_w.max() * 1.05
    sh_top_nice = np.ceil(sh_top / 20) * 20

    d.set(
        title='(d) Hydraulic storage through time',
        xlabel='Date',
        ylabel=r'$s_h$ [mm]'
    )
    d.set_ylim(top=sh_top_nice)
    d.grid(alpha=.20)

    # ============================================================================
    # Save
    # ============================================================================

    fig.suptitle(
        f'Figure 1 | basin {gid}, {src}, {year}',
        fontsize=13
    )

    for folder, transparent in [(opaque, False), (transparent_dir, True)]:
        output = folder / 'Figure_1_New_Mexico_Watershed_Example.png'
        fig.savefig(output, dpi=300, bbox_inches='tight', transparent=transparent,
                    facecolor='none' if transparent else 'white')
        print('Wrote:', output)
    plt.close(fig)


if __name__ == '__main__':
    for basin in ['08271000']:
        plot(basin)
