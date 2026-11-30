"""
Plotting code for figure_plotting/computational_effects/mibitof_fits.ipynb (Figure 3).

Border-effect fit summary on the 841 MIBI-TOF images for the graph settings a squidpy or Giotto user actually gets
(columns): squidpy's default Delaunay (no cutoff), Giotto's default Delaunay (maximum_distance = "auto"), squidpy's
default kNN k=6, kNN k=6 with squidpy's percentile=95 cutoff, and the radius graph with the per-cohort radius
(median over images of the mean 6th-NN distance). Rows are the measures squidpy's centrality_scores offers
(degree, clustering, closeness), from local to global. The other cutoff variants (Delaunay percentile 99/95/90,
kNN percentile 90) and kNN k=10/15, radius 20/30 µm have the same CSVs and go to the supplement.

A (left of each row): a map of one example image coloured by that measure, with image and graph type chosen in
example_scores.py. Colours are clipped to the image's 2nd-98th percentile (YlOrRd, as in the other figures);
colour bar ticks at the 2nd percentile, midpoint and 98th percentile.

C-E: the downstream consequence on squidpy's IMC demo FOV (data from imc_centrality.py, squidpy's default kNN k=6
graph). C: the FOV, cells coloured by type (squidpy's colours, muted so they don't compete with A-B). D: every
cell's distance to the border (dots in the same muted colours, seeded vertical jitter) and the cell type's median
(bar); rows sorted by that median, border-near on top. E (neutral grey): per-cell-type mean closeness as %
deviation from the FOV mean, raw (open) vs. BOSPERRUS-corrected (filled) -- relative to the FOV mean so that the
correction's overall level shift doesn't hide the differences between cell types.

B: each (measure, graph setting) cell is a mini "jointplot":
  - main panel: every non-Constant dataset's fitted curve. y is anchored to observed_effect_strength (not min-max
    normalized), so y(0) at the border equals observed_effect_strength exactly and y(d_max) at the interior is
    always 0 -- sign and magnitude are both real, comparable quantities. Constant Fit rows are flat lines at y=0
    by definition and aren't drawn (indistinguishable from the zero-reference line).
  - top margin: distribution of observed_half_life, split by winning fit type (Constant Fit as a spike).
  - right margin: same idea for observed_effect_strength.

Every marginal curve/spike is scaled by that fit type's share of the cell's dataset count, so the area under each
curve reads as "how often did this fit type win", including Constant Fit (no border effect detected), drawn as a
narrow spike at 0 since its half-life and effect strength are identically 0.

The y-axis is shared within a row (graph settings directly comparable for one measure), not across rows.
Each row scales symmetrically around 0 to the largest 97th-percentile |effect_strength| of its cells.

Data: results/computational_effects/mibitof_fits_squidpy/ (src/computational_effects/compute_fits.py,
example_scores.py) and results/computational_effects/mibitof_fits/imc_centrality.csv (imc_centrality.py).
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bosperrus.fit import ExponentialSaturationFit, MichaelisMentenFit, PiecewiseLinearFit
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde, norm

ROOT = Path(__file__).resolve().parent.parent.parent

# Arial: text is drawn in the metric-identical Liberation Sans (figure_plotting/fonts/) and renamed to Arial in the
# saved SVG (save_svg), so it stays editable (svg.fonttype none), as in the other figure notebooks.
for _ttf in sorted((ROOT / "figure_plotting" / "fonts").glob("LiberationSans-*.ttf")):
    font_manager.fontManager.addfont(str(_ttf))
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7,
    "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "svg.fonttype": "none", "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic", "mathtext.default": "regular",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})
SCORE_CMAP = "YlOrRd"  # per-cell score maps, as in the pipeline, spatial-omics and physically-realised figures
PANEL_LETTER = dict(fontsize=9, fontweight="bold", va="bottom", ha="left")

MEASURES = ["degree", "clustering", "closeness"]  # what squidpy's centrality_scores offers
IMC_MEASURE = "closeness"

# column header -> graph type (compute_fits.py naming)
REPRESENTATIVE = {
    "Delaunay,\nsquidpy default": "delaunay",
    "Delaunay,\nGiotto default": "delaunay_giotto-auto",
    "k-NN, k=6": "knn_k=6",
    "k-NN, k=6,\n95$^{th}$-percentile": "knn_k=6_pct=95",
    "Radius": "radius_cohort_k=6",
}
FAMILIES = list(REPRESENTATIVE.keys())
# A: title above each example map
EXAMPLE_TITLE = {"radius_cohort_k=6": "Radius graph", "knn_k=6": "k-NN, k=6, squidpy", "delaunay": "Delaunay, squidpy"}
# panel titles (after the bold letter)
PANEL_TITLE = {"A": "Examples", "B": "Systematic boundary effects on proximity-induced graphs",
               "C": "IMC example, squidpy", "D": "Cell-type-specific positions",
               "E": "Cell-type-specific closeness centrality"}
LEGEND_ORDER = ["Piecewise Linear Fit", "Exponential Saturation Fit", "Michaelis-Menten Fit", "Constant Fit"]
RESULTS = ROOT / "results" / "computational_effects" / "mibitof_fits_squidpy"
IMC_CSV = ROOT / "results" / "computational_effects" / "mibitof_fits" / "imc_centrality.csv"

# manuscript text width: letterpaper (8.5 in) minus 2 x 2 cm margins (olplainarticle.cls), figure at \linewidth
TEXT_WIDTH_IN = 8.5 - 4 / 2.54

CURVE_FIT_ORDER = ["Piecewise Linear Fit", "Exponential Saturation Fit", "Michaelis-Menten Fit"]

# coordinates are scaled so the longer image side is 1 before
# distance_to_convex_hull; the images are near-square (median aspect 1.001), so
# d_max is consistent across datasets (measured 0.483 +/- 0.017 over an
# 80-dataset random sample) -- used as a shared
# stand-in for each dataset's own d_max, since it isn't stored in the
# per-graph-type CSVs.
D_MAX_APPROX = 0.483
X_AXIS_MAX = 0.5  # displayed x range; curves/densities still stop at D_MAX_APPROX (no extrapolation)
_EPS = 1e-10
# narrow gaussian standing in for Constant Fit's zero-variance spike, as a
# fraction of each margin's own range
SPIKE_SIGMA_FRAC = 0.02

CURVE_FN = {
    "Piecewise Linear Fit": lambda d, r: PiecewiseLinearFit.piecewise_plateau(
        d, r["piecewise_linear_b"], r["piecewise_linear_m"], r["piecewise_linear_c"]),
    "Exponential Saturation Fit": lambda d, r: ExponentialSaturationFit.exp_sat(
        d, r["exponential_saturation_a"], r["exponential_saturation_b"], r["exponential_saturation_c"]),
    "Michaelis-Menten Fit": lambda d, r: MichaelisMentenFit.michaelis_menten(
        d, r["michaelis_menten_a"], r["michaelis_menten_b"], r["michaelis_menten_c"]),
}

X_GRID = np.linspace(0, D_MAX_APPROX, 60)
HALFLIFE_GRID = np.linspace(0, D_MAX_APPROX, 100)
LINE_ALPHA = 0.035


def load_data():
    """Read the per-graph-type fit_quality CSVs written by compute_fits.py for
    the representative graph types, restricted to MEASURES. Includes Constant
    Fit rows (unlike earlier revisions) -- they're needed to compute each fit
    type's true share of the cell's datasets."""
    dfs = []
    for gt in REPRESENTATIVE.values():
        fits_csv = RESULTS / f"{gt}_graph_level_fits.csv"
        df = pd.read_csv(fits_csv, index_col=0)
        df["graph_type"] = gt
        df["measure"] = df.index
        dfs.append(df)
    combined = pd.concat(dfs).reset_index(drop=True)
    return combined[combined["measure"].isin(MEASURES)].copy()


def set_three_ticks(ax):
    """Exactly 3 evenly-spaced, labeled ticks per axis (min/mid/max of the
    current view limits) -- call after xlim/ylim are finalized."""
    for set_ticks, set_labels, get_lim in (
        (ax.set_xticks, ax.set_xticklabels, ax.get_xlim),
        (ax.set_yticks, ax.set_yticklabels, ax.get_ylim),
    ):
        lo, hi = get_lim()
        ticks = np.linspace(lo, hi, 3)
        set_ticks(ticks)
        set_labels([f"{t:.2g}" for t in ticks])


def kde_or_none(values, grid):
    """gaussian_kde requires >1 distinct value; returns None for degenerate
    (too few, or zero-variance) inputs rather than raising."""
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if len(values) < 5 or values.std() < 1e-8:
        return None
    return gaussian_kde(values)(grid)


def y_abs_max(sub):
    """Half-height of a cell's y-axis."""
    non_baseline = sub[sub["best_fit_type"] != "Constant Fit"]
    # 97th percentile rather than the true max: observed_effect_strength is only
    # bounded to [-1, 1] when the border and center values share a sign -- a
    # curve that crosses zero between them can spike much further out, and a
    # handful of such outliers would otherwise dictate the whole axis, squeezing
    # everything else into a fraction of the panel.
    y = np.percentile(non_baseline["observed_effect_strength"].abs(), 97) if len(non_baseline) else 0.05
    return max(y, 0.05) * 1.1


def plot_cell(ax_main, ax_top, ax_right, sub, fit_palette, y_max):
    n_total = len(sub)
    non_baseline = sub[sub["best_fit_type"] != "Constant Fit"]

    segments_by_model = {m: [] for m in CURVE_FIT_ORDER}
    for _, row in non_baseline.iterrows():
        model = row["best_fit_type"]
        S = CURVE_FN[model](X_GRID, row)
        c_border, c_center = S[0], S[-1]
        shape = (S - c_center) / (c_border - c_center + _EPS)
        segments_by_model[model].append(np.column_stack([X_GRID, shape * row["observed_effect_strength"]]))

    es_grid = np.linspace(-y_max, y_max, 100)
    spike_sigma_x = SPIKE_SIGMA_FRAC * D_MAX_APPROX
    spike_sigma_y = SPIKE_SIGMA_FRAC * y_max

    for model in CURVE_FIT_ORDER:
        segs = segments_by_model[model]
        if segs:
            color = to_rgba(fit_palette[model], alpha=LINE_ALPHA)
            lc = LineCollection(segs, colors=[color] * len(segs), linewidths=0.8)
            lc.set_rasterized(True)  # thousands of paths per panel -- keep vector output size sane
            ax_main.add_collection(lc)

        model_rows = sub[sub["best_fit_type"] == model]
        frac = len(model_rows) / n_total if n_total else 0
        if frac == 0:
            continue

        hl_density = kde_or_none(model_rows["observed_half_life"] * D_MAX_APPROX, HALFLIFE_GRID)
        if hl_density is not None:
            hl_density = hl_density * frac
            ax_top.fill_between(HALFLIFE_GRID, hl_density, color=fit_palette[model], alpha=0.35, lw=0)
            ax_top.plot(HALFLIFE_GRID, hl_density, color=fit_palette[model], lw=1)

        es_density = kde_or_none(model_rows["observed_effect_strength"], es_grid)
        if es_density is not None:
            es_density = es_density * frac
            ax_right.fill_betweenx(es_grid, es_density, color=fit_palette[model], alpha=0.35, lw=0)
            ax_right.plot(es_density, es_grid, color=fit_palette[model], lw=1)

    # Constant Fit: half_life and effect_strength are identically 0 (no spread
    # -> no real KDE possible), represented as a narrow spike whose area still
    # equals its share.
    n_const = (sub["best_fit_type"] == "Constant Fit").sum()
    frac_const = n_const / n_total if n_total else 0
    if frac_const > 0:
        spike_x = frac_const * norm(0, spike_sigma_x).pdf(HALFLIFE_GRID)
        ax_top.fill_between(HALFLIFE_GRID, spike_x, color=fit_palette["Constant Fit"], alpha=0.5, lw=0)
        ax_top.plot(HALFLIFE_GRID, spike_x, color=fit_palette["Constant Fit"], lw=1)

        spike_y = frac_const * norm(0, spike_sigma_y).pdf(es_grid)
        ax_right.fill_betweenx(es_grid, spike_y, color=fit_palette["Constant Fit"], alpha=0.5, lw=0)
        ax_right.plot(spike_y, es_grid, color=fit_palette["Constant Fit"], lw=1)

    ax_main.axhline(0, color="#898781", lw=0.7, zorder=0)
    ax_main.set_xlim(0, X_AXIS_MAX)
    ax_main.set_ylim(-y_max, y_max)
    ax_main.spines[["top", "right"]].set_visible(False)
    ax_main.tick_params(labelsize=6)
    set_three_ticks(ax_main)
    for ax in (ax_top, ax_right):
        ax.axis("off")


def plot_example(ax_map, ax_cbar, ex):
    """Map of the example image coloured by one measure, clipped to its 2nd-98th percentile; y inverted to match
    image orientation; the graph setting above."""
    vmin, vmax = np.percentile(ex["score"], [2, 98])
    sc = ax_map.scatter(ex["x"], ex["y"], c=ex["score"].clip(vmin, vmax), cmap=SCORE_CMAP,
                        vmin=vmin, vmax=vmax, s=0.5, lw=0, rasterized=True)
    ax_map.set_aspect("equal")
    ax_map.invert_yaxis()
    ax_map.axis("off")
    ax_map.set_title(EXAMPLE_TITLE[ex["graph_type"].iloc[0]], fontsize=7, pad=3)
    ticks = np.linspace(vmin, vmax, 3)
    cbar = plt.colorbar(sc, cax=ax_cbar, ticks=ticks)
    cbar.ax.set_yticklabels([f"{t:.2g}" for t in ticks])
    cbar.ax.tick_params(labelsize=5.5, length=2, width=0.4, pad=1)
    cbar.outline.set_linewidth(0.4)


KEEP_CASE = ("k-NN", "p53", "squidpy")  # names written in lower case on purpose


def cap(text):
    """Capitalise the first word of a label (figure convention), unless it starts with a name in KEEP_CASE."""
    return text if not text or text.startswith(KEEP_CASE) else text[0].upper() + text[1:]


IMC_NEUTRAL = "#666666"  # E: raw/corrected markers
IMC_DOT = "#999999"  # D: cell dots (no cell-type colours: the figure keeps colour for scores and fits)


def relative_means(imc, measure, kind):
    """Per-cell-type mean as % deviation from the FOV mean."""
    col = f"{measure}_{kind}"
    return (imc.groupby("cell_type")[col].mean() / imc[col].mean() - 1) * 100


def plot_imc(fig, gs_bottom, imc):
    """IMC example: FOV map coloured by raw closeness in the score colour map of A (C); every cell's distance to
    the border with the cell type's median (D); per-cell-type mean closeness raw vs. corrected (E).
    Cell types sorted by that median, border-near on top. Returns the axes for the panel letters."""
    order = imc.groupby("cell_type")["d"].median().sort_values()
    y = np.arange(len(order))[::-1]
    ypos = dict(zip(order.index, y, strict=True))
    counts = imc["cell_type"].value_counts().loc[order.index]
    # distance relative to the longer FOV side, as the x axis of B
    side = max(np.ptp(imc["x"]), np.ptp(imc["y"]))
    d_rel = imc["d"] / side

    # C: raw closeness in the score colour map of A, clipped to its 2nd-98th percentile (the correction is shown in E)
    gs_c = gs_bottom[0, 0].subgridspec(3, 4, width_ratios=[0.05, 1.0, 0.07, 0.3], height_ratios=[0.08, 1, 0.08],
                                       wspace=0.08, hspace=0)
    ax_fov = fig.add_subplot(gs_c[1, 1])
    cbar_gs = gs_c[1, 2].subgridspec(3, 1, height_ratios=[0.2, 0.6, 0.2])
    plot_example(ax_fov, fig.add_subplot(cbar_gs[1, 0]),
                 pd.DataFrame({"x": imc["x"], "y": imc["y"], "score": imc[f"{IMC_MEASURE}_raw"],
                               "graph_type": "knn_k=6"}))
    ax_fov.set_title(f"{cap(IMC_MEASURE)}, k-NN, k=6", fontsize=7, pad=3)

    ax_pos = fig.add_subplot(gs_bottom[0, 2])
    ax = fig.add_subplot(gs_bottom[0, 4], sharey=ax_pos)
    raw = relative_means(imc, IMC_MEASURE, "raw").loc[order.index]
    corrected = relative_means(imc, IMC_MEASURE, "corrected").loc[order.index]
    ax.axvline(0, color="#cccccc", lw=0.6, zorder=0)
    ax.hlines(y, raw, corrected, color="#cccccc", lw=1, zorder=1)
    ax.scatter(raw, y, facecolor="white", edgecolor=IMC_NEUTRAL, s=12, lw=0.9, zorder=2)
    ax.scatter(corrected, y, color=IMC_NEUTRAL, s=12, zorder=3)
    ax.set_xlabel(f"Mean {IMC_MEASURE} vs. FOV mean (%)")
    ax.tick_params(axis="y", length=0, labelleft=False)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", mfc="white", mec="#555555", ms=4, label="Raw"),
                       Line2D([], [], ls="", marker="o", color="#555555", ms=4, label="Corrected")],
              frameon=False, loc="center left", bbox_to_anchor=(0.97, 0.5), ncol=1, handletextpad=0.1,
              borderaxespad=0)

    rng = np.random.default_rng(0)  # vertical jitter of the cell dots
    jitter = rng.uniform(-0.28, 0.28, len(imc))
    ax_pos.scatter(d_rel, imc["cell_type"].map(ypos) + jitter, color=IMC_DOT, s=0.8, lw=0, alpha=0.5,
                   rasterized=True)
    ax_pos.vlines(order.values / side, y - 0.38, y + 0.38, color="#333333", lw=1.2)
    ax_pos.set_xlim(0, X_AXIS_MAX)
    ax_pos.set_xticks([0, 0.25, 0.5], ["0", "0.25", "0.5"])
    ax_pos.set_xlabel("Distance to border")
    ax_pos.set_yticks(y, [f"{cap(t)} ({n})" for t, n in counts.items()], fontsize=6)
    ax_pos.tick_params(axis="y", length=0)
    ax_pos.spines["left"].set_visible(False)
    ax_pos.legend(handles=[Line2D([], [], ls="", marker="o", color="#888888", ms=2, label="Cell"),
                           Line2D([], [], ls="", marker="|", color="#333333", ms=6, mew=1.2, label="Median")],
                  frameon=False, loc="center left", bbox_to_anchor=(1.03, 0.5), ncol=1, handletextpad=0.1,
                  borderaxespad=0)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    for a in (ax, ax_pos):
        a.set_ylim(-0.6, len(order) - 0.4)
    return ax_fov, ax_pos, ax


def panel_title(fig, x, y, letter, right=0.995, title=None):
    """Bold panel letter followed by the panel title (PANEL_TITLE[letter] unless given), bottom-left at figure
    coordinates (x, y); shifted left if it would run past `right`."""
    t = fig.text(x, y, letter, **PANEL_LETTER)
    title = fig.text(x, y, PANEL_TITLE[letter] if title is None else title, fontsize=PANEL_LETTER["fontsize"],
                     va="bottom", ha="left")
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    w_letter = t.get_window_extent().transformed(inv).width + 0.006
    w_title = title.get_window_extent().transformed(inv).width
    x = min(x, right - w_letter - w_title)
    t.set_x(x)
    title.set_x(x + w_letter)


def plot_metrics(data, examples, imc, fit_palette):
    """Figure 3: A example maps (one row per measure), B fit grid (measures x graph settings), C-E IMC example."""
    n_rows, n_cols = len(MEASURES), len(FAMILIES)
    # inches; the figure height is the sum of the block heights
    # header (panel titles, legend, column titles), then (marginal, main, gap) per measure
    top_h = [0.66] + [0.34, 0.68, 0.16] * n_rows
    bottom_h = 1.75
    gap_h = 0.6
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, sum(top_h) + gap_h + bottom_h))
    outer = GridSpec(3, 1, figure=fig, height_ratios=[sum(top_h), gap_h, bottom_h], hspace=0,
                     left=0.07, right=0.99, top=0.995, bottom=0.06)
    # columns: map, colour bar, gap, then (main, right marginal) per graph setting
    gs = outer[0].subgridspec(len(top_h), 3 + 2 * n_cols, height_ratios=top_h,
                              width_ratios=[1.0, 0.07, 0.95] + [0.72, 0.36] * n_cols, hspace=0, wspace=0.07)

    maps, fits = [], []
    for ri, measure in enumerate(MEASURES):
        r = 1 + ri * 3  # marginal row; main row is r + 1
        ax_map = fig.add_subplot(gs[r:r + 2, 0])
        cbar_gs = gs[r:r + 2, 1].subgridspec(3, 1, height_ratios=[0.2, 0.6, 0.2])
        plot_example(ax_map, fig.add_subplot(cbar_gs[1, 0]), examples[examples["measure"] == measure])
        ax_map.text(-0.1, 0.5, cap(measure), transform=ax_map.transAxes, rotation=90, ha="right", va="center",
                    fontsize=7)
        maps.append(ax_map)

        sub_row = data[data["measure"] == measure]
        y_max = max(y_abs_max(sub_row[sub_row["graph_type"] == gt]) for gt in REPRESENTATIVE.values())
        for ci, family in enumerate(FAMILIES):
            c = 3 + ci * 2
            ax_main = fig.add_subplot(gs[r + 1, c])
            ax_top = fig.add_subplot(gs[r, c], sharex=ax_main)
            ax_right = fig.add_subplot(gs[r + 1, c + 1], sharey=ax_main)
            sub = sub_row[sub_row["graph_type"] == REPRESENTATIVE[family]]
            plot_cell(ax_main, ax_top, ax_right, sub, fit_palette, y_max)
            if ri == 0:
                ax_top.set_title(family, fontsize=7, pad=2)
            if ci == 0:
                ax_main.set_ylabel(cap(measure), fontsize=7, labelpad=1)
                fits.append((ax_top, ax_main))
            else:
                ax_main.tick_params(labelleft=False)
            if ri == n_rows - 1:
                if ci == n_cols // 2:
                    ax_main.set_xlabel("Distance to border (relative to the longer image side)", fontsize=7)
            else:
                ax_main.tick_params(labelbottom=False)

    fig.canvas.draw()
    # one "Effect strength" label for all rows of B, left of the per-row measure labels
    y_mid = 0.5 * (fits[0][1].get_position().y1 + fits[-1][1].get_position().y0)
    label_x = min(a.get_tightbbox().transformed(fig.transFigure.inverted()).x0 for _, a in fits)
    fig.text(label_x - 0.016, y_mid, "Effect strength", rotation=90, ha="right", va="center", fontsize=7)

    # panel titles A and B, legend of the winning models in a grey box underneath B's title
    y_title = 1 - 0.13 / fig.get_figheight()
    panel_title(fig, 0.005, y_title, "A")
    b_x0 = label_x - 0.045
    panel_title(fig, b_x0, y_title, "B")
    handles = [Line2D([], [], ls="", label="Winning model:")]
    handles += [Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=fit_palette[m], mew=1.4,
                       label=m.removesuffix(" Fit").capitalize().replace("menten", "Menten"))
                for m in LEGEND_ORDER]
    leg_h = 0.2 / fig.get_figheight()
    y_leg = y_title - 0.05 / fig.get_figheight() - leg_h
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(b_x0, y_leg, 0.99 - b_x0, leg_h),
               mode="expand", ncol=len(handles), frameon=True, facecolor="#eeeeee", edgecolor="none",
               fancybox=False, framealpha=1, handlelength=0.8, handletextpad=0.3, borderaxespad=0,
               borderpad=0.35, fontsize=7)

    gs_bottom = outer[2].subgridspec(1, 6, width_ratios=[1.25, 1.05, 1.2, 0.6, 1.1, 0.5], wspace=0)
    ax_fov, ax_pos, ax_cl = plot_imc(fig, gs_bottom, imc)
    fig.canvas.draw()
    y_cde = ax_pos.get_position().y1 + 0.02
    panel_title(fig, 0.005, y_cde, "C")
    # D's title starts left of its long cell-type labels
    d_x0 = ax_pos.get_tightbbox().transformed(fig.transFigure.inverted()).x0
    panel_title(fig, d_x0 - 0.01, y_cde, "D")
    panel_title(fig, ax_cl.get_position().x0 - 0.02, y_cde, "E")
    return fig


def save_svg(fig, fname, dpi=600):
    """Save as SVG (rasterised layers at dpi) with the font named Arial."""
    fig.savefig(fname, format="svg", dpi=dpi)
    Path(fname).write_text(Path(fname).read_text().replace("Liberation Sans", "Arial"))


def save_pdf(fig, fname, dpi=600):
    """Save as PDF for the manuscript: TrueType fonts embedded (Liberation Sans = Arial metrics), rasterised
    layers at dpi."""
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(fname, format="pdf", dpi=dpi)


def load_all():
    """Everything plot_metrics needs: fits, example maps, IMC example and the fit palette."""
    with open(ROOT / "fit_palette.json") as f:
        fit_palette = json.load(f)
    return dict(data=load_data(), examples=pd.read_csv(RESULTS / "figure3_examples.csv"),
                imc=pd.read_csv(IMC_CSV), fit_palette=fit_palette)
