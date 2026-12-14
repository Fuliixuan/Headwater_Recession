#!/usr/bin/env python3
"""Draw overall snow-colored Budyko curve and signed-deviation schematic."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


OMEGA = 2.20653655686394
SLOPE_CUT = 6.232730388641357
OMEGAS = [1.1, 1.5, 2.0, 2.6, 4.0]
SIZES = np.linspace(25, 60, 5)


def fu(phi, omega=OMEGA):
    return 1 + phi - (1 + phi ** omega) ** (1 / omega)


def output_path(directory, stem, transparent):
    suffix = '_Tran' if transparent else ''
    return directory / f'{stem}{suffix}.png'


def add_storage_sizes(data):
    d = data.copy()
    d['lg_sh'] = np.log10(d.sh_qmin_to_q99_mm_w)
    d['storage_size_class'], edges = pd.qcut(d.lg_sh, 5, labels=False, retbins=True, duplicates='drop')
    d['size'] = d.storage_size_class.map(dict(enumerate(SIZES)))
    return d, edges


def storage_handles(edges):
    return [Line2D([], [], marker='o', color='#666', markerfacecolor='#d0d0d0', markeredgecolor='#242424', linestyle='none',
                   markersize=np.sqrt(size) / 1.72, label=rf'$10^{{{edges[i]:.2f}}} \leq s_h < 10^{{{edges[i + 1]:.2f}}}$')
            for i, size in enumerate(SIZES)]


def draw_budyko(data, path, transparent):
    d = data.dropna(subset=['aridity_pet_p', 'evaporative_index_et_p', 'snow_fraction_matched_budyko_years', 'sh_qmin_to_q99_mm_w'])
    d, edges = add_storage_sizes(d)
    grid = np.linspace(0, d.aridity_pet_p.max() + .45, 500)
    fig, ax = plt.subplots(figsize=(7.3, 5.6))
    points = ax.scatter(d.aridity_pet_p, d.evaporative_index_et_p, c=d.snow_fraction_matched_budyko_years,
                        cmap='Blues', vmin=0, vmax=1, s=d['size'], alpha=.88, edgecolors='#303030', linewidths=.2, zorder=2)
    ax.plot(grid, fu(grid), color='black', lw=1.8, label=fr'Fu curve ($\omega={OMEGA:.3f}$)', zorder=3)
    ax.plot(grid, np.minimum(grid, 1), ':', color='.45', lw=1.35, label='Water / energy limits', zorder=1)
    ax.set(xlim=(0, grid.max()), ylim=(-.05, 1.05), xlabel='Mean annual PET / P', ylabel='Mean annual (1 − Q / P)',
           title=f'All CAMELS basins (n={len(d)})')
    ax.legend(handles=storage_handles(edges) + [Line2D([], [], color='black', lw=1.8, label=fr'Fu curve ($\omega={OMEGA:.3f}$)'),
                                                  Line2D([], [], color='.45', ls=':', lw=1.35, label='Water / energy limits')],
              loc='lower right', frameon=True, fontsize=7.2)
    cb = fig.colorbar(points, ax=ax, pad=.02, fraction=.045)
    cb.set_label('Snow fraction')
    fig.tight_layout()
    fig.savefig(path, dpi=350, transparent=transparent)
    plt.close(fig)


def draw_regional_snow(data, path, transparent):
    d = data.dropna(subset=['aridity_pet_p', 'evaporative_index_et_p', 'snow_fraction_matched_budyko_years', 'sh_qmin_to_q99_mm_w', 'region']).copy()
    d, edges = add_storage_sizes(d)
    snow_cut = d.snow_fraction_matched_budyko_years.median()
    d['snow_class'] = np.where(d.snow_fraction_matched_budyko_years < snow_cut, 'Low snow', 'High snow')
    colors = {'Low snow': '#B7D4EA', 'High snow': '#006199'}
    xmax = d.aridity_pet_p.max() + .3
    grid = np.linspace(0, xmax, 500)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.3), sharex=True, sharey=True)
    for ax, region in zip(axes, ['West', 'East']):
        subset = d[d.region.eq(region)]
        for label in ['Low snow', 'High snow']:
            q = subset[subset.snow_class.eq(label)]
            ax.scatter(q.aridity_pet_p, q.evaporative_index_et_p, s=q['size'], alpha=.88, color=colors[label],
                       edgecolors='#303030', linewidths=.2, label=f'{label} (n={len(q)})', zorder=2)
        ax.plot(grid, fu(grid), color='black', lw=1.8, zorder=3)
        ax.plot(grid, np.minimum(grid, 1), ':', color='.45', lw=1.35, zorder=1)
        ax.set(title=region, xlim=(0, xmax), ylim=(-.05, 1.05), xlabel='Mean annual PET / P')
        snow_handles = [Line2D([], [], marker='o', color='none', markerfacecolor=colors[label], markeredgecolor='#303030', linestyle='none',
                               markersize=6, label=f'{label} (n={(subset.snow_class == label).sum()})') for label in ['Low snow', 'High snow']]
        ax.legend(handles=(snow_handles + storage_handles(edges) if region == 'West' else snow_handles), loc='lower right', fontsize=7.2, frameon=True)
    axes[0].set_ylabel('Mean annual (1 − Q / P)')
    fig.suptitle(f'Budyko curves by snow fraction (split = {snow_cut:.3f}; Fu ω = {OMEGA:.3f})', y=.99)
    fig.tight_layout()
    fig.savefig(path, dpi=350, transparent=transparent)
    plt.close(fig)


def draw_schematic(path, transparent):
    phi = 1.25
    expected = fu(phi)
    upper, lower = expected + .18, expected - .18
    grid = np.linspace(0, 2.3, 400)
    fig, ax = plt.subplots(figsize=(7.3, 5.6))
    ax.plot(grid, fu(grid), color='black', lw=1.8, label='Budyko expectation')
    ax.plot(grid, np.minimum(grid, 1), ':', color='.55', lw=2.0, label='Water / energy limits')
    ax.vlines(phi, lower, upper, color='.55', ls=':', lw=1)
    ax.scatter([phi], [expected], s=42, c='black', zorder=3)
    ax.scatter([phi, phi], [upper, lower], s=54, c=['#BA5A5A', '#4C78A8'], edgecolors='#303030', linewidths=.3, zorder=4)
    ax.annotate('', (phi, upper), (phi, expected), arrowprops={'arrowstyle': '<->', 'color': '#BA5A5A', 'lw': 1.5})
    ax.annotate('', (phi, lower), (phi, expected), arrowprops={'arrowstyle': '<->', 'color': '#4C78A8', 'lw': 1.5})
    ax.annotate('Positive deviation\nunder-generates runoff', (phi, upper), xytext=(2.22, .88), color='#BA5A5A',
                ha='right', va='center', fontsize=15, arrowprops={'arrowstyle': '-', 'color': '#BA5A5A', 'lw': .8})
    ax.annotate('Negative deviation\nover-generates runoff', (phi, lower), xytext=(2.22, .31), color='#4C78A8',
                ha='right', va='center', fontsize=15, arrowprops={'arrowstyle': '-', 'color': '#4C78A8', 'lw': .8})
    ax.text(.03, .96, r'$\Delta = ET/P - Fu(PET/P)$', transform=ax.transAxes, va='top', fontsize=11)
    ax.set(xlim=(0, 2.3), ylim=(-.03, 1.05), xlabel='Mean annual PET / P', ylabel='Mean annual (1 − Q / P)',
           title='Signed Budyko deviation')
    ax.legend(loc='lower right', frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=350, transparent=transparent)
    plt.close(fig)


def draw_five_curves(data, path, transparent):
    d = data.dropna(subset=['aridity_pet_p', 'evaporative_index_et_p', 'slope_mean_deg', 'snow_fraction_matched_budyko_years']).copy()
    snow_cut = d.snow_fraction_matched_budyko_years.median()
    d['class'] = np.where(d.slope_mean_deg < SLOPE_CUT, 'Low slope', 'High slope')
    d['class'] += np.where(d.snow_fraction_matched_budyko_years < snow_cut, ' · low snow', ' · high snow')
    d['class'] += np.where(d.aridity_pet_p < 1, ' · humid', ' · arid')
    classes = [f'{slope} · {snow} snow · {climate}' for slope in ['Low slope', 'High slope']
               for snow in ['low', 'high'] for climate in ['humid', 'arid']]
    colors = dict(zip(classes, ['#4E79A7', '#A0CBE8', '#59A14F', '#8CD17D', '#F28E2B', '#FFBE7D', '#B07AA1', '#D4A6C8']))
    xmax = d.aridity_pet_p.max() + .3
    grid = np.linspace(0, xmax, 600)
    fig, ax = plt.subplots(figsize=(8.3, 7.1))
    for omega in OMEGAS:
        style = '-' if omega == 2.6 else (0, (2, 2))
        width = 2.1 if omega == 2.6 else 1.45
        ax.plot(grid, fu(grid, omega), ls=style, lw=width, color='#006199', zorder=1)
        x = xmax - 1.0
        ax.text(x, fu(x, omega), rf'$\omega={omega:.1f}$', color='#006199', va='center', fontsize=18,
                bbox={'facecolor': 'white', 'alpha': .5, 'edgecolor': 'none', 'pad': .35})
    ax.plot(grid, np.minimum(grid, 1), color='black', lw=1.35, zorder=1)
    for label in classes:
        q = d[d['class'].eq(label)]
        if len(q):
            ax.scatter(q.aridity_pet_p, q.evaporative_index_et_p, s=27, alpha=.83, color=colors[label],
                       edgecolors='#303030', linewidths=.2, label=f'{label} (n={len(q)})', zorder=2)
    ax.set(xlim=(0, xmax), ylim=(-.05, 1.08), xlabel=r'$\phi = PET/P$', ylabel='ET/P',
           title=fr'Budyko families and slope–snow–aridity classes (snow split={snow_cut:.3f})')
    fig.tight_layout()
    fig.subplots_adjust(bottom=.30)
    key = fig.add_axes([.11, .025, .78, .15])
    key.set(xlim=(0, 4), ylim=(0, 2))
    key.set_axis_off()
    key.set_title(f'Point-color key: slope split = {SLOPE_CUT:.2f}° · snow fraction split = {snow_cut:.3f} · aridity split = 1.00', fontsize=8, pad=1)
    for i, label in enumerate(classes):
        col, row = i % 4, 1 - i // 4
        slope, snow, climate = label.split(' · ')
        key.scatter(col + .03, row + .48, s=60, color=colors[label], edgecolors='#303030', linewidths=.25)
        key.text(col + .14, row + .48, f'{slope}\n{snow}\n{climate}', va='center', fontsize=8)
    fig.savefig(path, dpi=350, transparent=transparent)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--transparent', action='store_true')
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(a.analysis)
    curve = output_path(a.output_dir, 'budyko_all_snow', a.transparent)
    schematic = output_path(a.output_dir, 'budyko_deviation_schematic', a.transparent)
    families = output_path(a.output_dir, 'budyko_five_omega_slope_snow_aridity', a.transparent)
    regional_snow = output_path(a.output_dir, 'budyko_west_east_snow_fraction', a.transparent)
    draw_budyko(data, curve, a.transparent)
    draw_regional_snow(data, regional_snow, a.transparent)
    draw_schematic(schematic, a.transparent)
    draw_five_curves(data, families, a.transparent)
    print(f'PASS: wrote {curve}, {regional_snow}, {schematic}, and {families}')


if __name__ == '__main__':
    main()
