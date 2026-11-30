"""
Plotting code for figure_plotting/correction_benchmark/sphere_benchmark.ipynb (sphere benchmark figure).
a-c: one example point set per pattern: uniform, von Mises-Fisher kappa = 1, mixture kappa = 1, 3, 5.
d: the cropped cap on a sphere (kept points dark, removed light).
e: violin plots (rows: measures, columns: graph settings) comparing
raw / detrended (linear, spline) / bosperrus-corrected (additive; sphere.py also
computes a log variant, not plotted) / SERN-corrected centralities against the uncropped ("original") sphere,
as Spearman correlations over all crop nodes (sphere.py also writes Pearson and a border-near quartile subset;
neither is plotted). Columns: the five graph settings of section 4 (sphere.GRAPH_TYPES). A yellow star marks the
method with the highest median correlation in each panel.
f: BOSPERRUS minus raw, median Spearman correlation, uniform vs. clustered (kappa = 1 and
kappa = 1, 3, 5 runs pooled), one block per graph setting under its violin column.

Data: results/correction_benchmark/sphere{,_detrend}/ (src/correction_benchmark/sphere.py).
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import font_manager
from matplotlib.gridspec import GridSpecFromSubplotSpec
from scipy.spatial import ConvexHull, cKDTree
from scipy.stats import vonmises_fisher

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src" / "correction_benchmark"))  # load_results, sphere (samplers)

from load_results import load_sphere  # noqa: E402

# box colours of the overview figure (input purple, selection yellow, aims green, fitting pink); bosperrus keeps its
# light blue
METHOD_PALETTE = {"raw": "#B997CD", "linear": "#FFE699", "spline": "#A0B98D", "bosperrus": "#8ABBD6",
                  "SERN": "#E198C7"}
# raw first as the reference, then by overall average rank (best first)
METHOD_ORDER = ["raw", "bosperrus", "spline", "linear", "SERN"]
METHOD_LABELS = {"raw": "Raw", "linear": "Linear detr.", "spline": "Spline detr.", "bosperrus": "bosperrus",
                 "SERN": "SERN"}
ROW_ORDER = ["delaunay", "delaunay_giotto-auto", "knn_k=6", "knn_k=6_pct=95", "radius_k=6"]
# column labels, as in the MIBI-TOF figure
ROW_LABELS = {"delaunay": "Delaunay,\nsquidpy default", "delaunay_giotto-auto": "Delaunay,\nGiotto default",
              "knn_k=6": "k-NN, k=6", "knn_k=6_pct=95": "k-NN, k=6,\n95$^{th}$-percentile", "radius_k=6": "Radius"}
TEXTWIDTH = (8.5 * 2.54 - 4.0) / 2.54  # letterpaper, 2 cm margins
for _ttf in sorted((ROOT / "figure_plotting" / "fonts").glob("LiberationSans-*.ttf")):
    font_manager.fontManager.addfont(str(_ttf))
# Arial as in the manuscript (Liberation Sans is metrically identical, for machines without Arial); sizes as in the
# MIBI-TOF figure
plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Liberation Sans"], "font.size": 7, "mathtext.fontset": "custom",
                     "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
                     "mathtext.default": "regular"})
PANEL_LETTER = dict(fontsize=9, fontweight="bold", va="bottom", ha="left")
MEASURES = ["degree", "clustering", "closeness"]  # as in the MIBI-TOF figure
MEASURE_LABELS = {"closeness": "Closeness", "clustering": "Clustering", "degree": "Degree"}
PATTERNS = {"Uniform": ["uniform"], "Clustered": ["kappa=1", "kappa=1,3,5"]}
CAP_RADIUS = 2.0  # as in sphere.py
N_POINTS = 5000  # as in sphere.py
HEAT_LIM = 0.1
# von Mises-Fisher clusters, by kappa: shades of black, darker = more concentrated
CLUSTER_COLORS = {1: "#8C8C8C", 3: "#4D4D4D", 5: "#000000"}

# The method with the highest median correlation in each panel gets a star
# (all of them if tied), in the shared palette's yellow.
WINNER_COLOR = json.load(open(ROOT / "fit_palette.json"))["Michaelis-Menten Fit"]
METHODS = METHOD_ORDER
N_SAMPLE = 200


def load_data(subdir="sphere"):
    """subdir="sphere_smooth": bosperrus with the smooth models only (SERN from sphere/, see load_results)."""
    all_dfs = load_sphere(ROOT / "results" / "correction_benchmark", subdir=subdir)
    all_dfs = all_dfs[all_dfs["measure"].isin(MEASURES) & all_dfs["graph_type"].isin(ROW_ORDER)].copy()

    all_dfs = all_dfs.rename(columns={
        "original vs. on crop": "raw",
        "original vs. BOSPERRUS corrected on crop": "bosperrus",
        "original vs. BOSPERRUS multiplicative on crop": "bosperrus_mult",
        "original vs. BOSPERRUS log on crop": "bosperrus_log",
        "original vs. linear detrended on crop": "linear",
        "original vs. spline detrended on crop": "spline",
        "original vs. SERN corrected on crop": "SERN",
    })
    all_dfs["radius"] = all_dfs["radius"].fillna(0)
    all_dfs["k"] = all_dfs["k"].fillna(0)

    if "node_subset" not in all_dfs:
        all_dfs["node_subset"] = "all"
    # signed correlations (since 2026-11-30); SERN is often negative

    all_dfs = all_dfs.reset_index(drop=True)
    all_dfs = all_dfs.iloc[all_dfs[METHODS].dropna(how="all").index]
    return all_dfs


def _basis(view):
    view = view / np.linalg.norm(view)
    e1 = np.cross(view, [0, 0, 1.0] if abs(view[2]) < 0.9 else [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    return view, e1, np.cross(view, e1)


DENSITY_RADIUS = 0.25  # rad; panel A shades every point by the number of points within this angle


def local_density(coords):
    """Number of points within DENSITY_RADIUS (chord length on the unit sphere) of each point."""
    chord = 2 * np.sin(DENSITY_RADIUS / 2)
    return np.array([len(n) for n in cKDTree(coords).query_ball_point(coords, chord)])


def plot_sphere(ax, coords, view, title, density, vmax, center=None, centers=()):
    """Orthographic view of the visible hemisphere, every point shaded in grey by its local density (one scale
    `vmax` for all spheres, so that the patterns are comparable; densest points on top). Cluster centres marked."""
    view, e1, e2 = _basis(view)
    idx = np.where(coords @ view > 0)[0]
    idx = idx[np.argsort(density[idx], kind="stable")]
    # grey floor: the sparsest points stay visible
    ax.scatter(coords[idx] @ e1, coords[idx] @ e2, s=0.9, c=density[idx], cmap="Greys", vmin=-0.35 * vmax,
               vmax=vmax, linewidths=0, rasterized=True)
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color="k", lw=0.5)
    if center is not None:
        _, u, w = _basis(center)
        border = np.cos(CAP_RADIUS) * center + np.sin(CAP_RADIUS) * (np.outer(np.cos(t), u) + np.outer(np.sin(t), w))
        vis = border @ view > 0
        ax.plot(np.where(vis, border @ e1, np.nan), np.where(vis, border @ e2, np.nan), color="k", lw=0.9)
    _mark_centers(ax, centers, view, e1, e2)
    _finish_sphere(ax, title)


def _mark_centers(ax, centers, view, e1, e2):
    """Cluster centres in their cluster colour: filled if on the visible hemisphere, open otherwise."""
    for mu, kappa in centers:
        front = mu @ view > 0
        x, y = mu @ e1, mu @ e2
        c = CLUSTER_COLORS[kappa]
        ax.plot(x, y, "o", ms=6, mfc=c if front else "none", mec="white" if front else c, mew=0.9, zorder=5)


def _finish_sphere(ax, title):
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=7, pad=2)


def plot_crop_schematic(ax, view, title, n=180, seed=3):
    """Schematic triangulation of a sparse uniform point set, with the cap border in red:
    edges with both ends in the cap (kept) dark, the rest light."""
    from sphere import sample_uniform_on_unit_sphere
    view, e1, e2 = _basis(view)
    pts = sample_uniform_on_unit_sphere(n, rng=np.random.default_rng(seed))
    # cap centre tilted so that its border runs across the visible hemisphere
    center = np.cos(CAP_RADIUS - 0.5) * view + np.sin(CAP_RADIUS - 0.5) * e2
    center /= np.linalg.norm(center)
    inside = np.arccos(np.clip(pts @ center, -1, 1)) <= CAP_RADIUS
    front = pts @ view > 0
    edges = {tuple(sorted((a, b))) for t in ConvexHull(pts).simplices
             for a, b in [(t[0], t[1]), (t[1], t[2]), (t[0], t[2])]}
    for a, b in edges:
        if front[a] and front[b]:
            kept = inside[a] and inside[b]
            ax.plot([pts[a] @ e1, pts[b] @ e1], [pts[a] @ e2, pts[b] @ e2], color="#333333" if kept else "#bbbbbb",
                    lw=0.4, zorder=1 if not kept else 2)
    ax.scatter(pts[front] @ e1, pts[front] @ e2, s=2.5, c=np.where(inside[front], "#333333", "#bbbbbb"),
               linewidths=0, zorder=3)
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color="k", lw=0.5)
    _, u, w = _basis(center)
    border = np.cos(CAP_RADIUS) * center + np.sin(CAP_RADIUS) * (np.outer(np.cos(t), u) + np.outer(np.sin(t), w))
    vis = border @ view > 0
    ax.plot(np.where(vis, border @ e1, np.nan), np.where(vis, border @ e2, np.nan), color="#D62728", lw=1.0, zorder=4)
    _finish_sphere(ax, title)


def pattern_gain(df, graph, measure, coords):
    s = df[(df.graph_type == graph) & (df.measure == measure) & df.coord_type.isin(coords)]
    return s["bosperrus"].median() - s["raw"].median()


def plot_pattern_heatmaps(axes, df):
    """One 2 x 3 block per graph setting (rows: point pattern, columns: measure), under its violin column."""
    measures = [m for m in MEASURES if m in set(df["measure"])]
    for c, (ax, g) in enumerate(zip(axes, ROW_ORDER, strict=True)):
        vals = np.array([[pattern_gain(df, g, m, coords) for m in measures] for coords in PATTERNS.values()])
        im = ax.imshow(vals, cmap="RdBu", vmin=-HEAT_LIM, vmax=HEAT_LIM, aspect="auto")
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                ax.text(j, i, f"{v:.2g}" if abs(v) >= 0.001 else "0", ha="center", va="center", fontsize=6,
                        color="white" if abs(v) > 0.6 * HEAT_LIM else "black")
        ax.set_xticks(range(len(measures)), [MEASURE_LABELS[m] for m in measures], fontsize=6, rotation=35,
                      ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(PATTERNS)), list(PATTERNS) if c == 0 else [], fontsize=6)
        ax.tick_params(length=0)
    return im


def heatmap_colorbar(fig, ax_mid, im):
    """Small horizontal colour bar centred above the middle heatmap, with "raw wins" / "bosperrus wins" at its ends."""
    cax = ax_mid.inset_axes([0.1, 1.45, 0.8, 0.13])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-HEAT_LIM, 0, HEAT_LIM])
    cb.ax.tick_params(labelsize=6, length=2, pad=1)
    cb.outline.set_linewidth(0.4)
    cmap = plt.get_cmap("RdBu")
    cax.text(-0.04, 0.5, "Raw wins", transform=cax.transAxes, ha="right", va="center", fontsize=6, color=cmap(0.0))
    cax.text(1.04, 0.5, "bosperrus wins", transform=cax.transAxes, ha="left", va="center", fontsize=6,
             color=cmap(1.0))


def plot_violins(axes, df):
    """Rows: measures, columns: graph settings."""
    measures = [m for m in MEASURES if m in set(df["measure"])]
    rng = np.random.default_rng(42)
    for r, m in enumerate(measures):
        for c, g in enumerate(ROW_ORDER):
            ax = axes[r, c]
            subset = df[(df.graph_type == g) & (df.measure == m)][METHODS]
            long = subset.melt(var_name="method", value_name="correlation").dropna()
            sns.violinplot(data=long, x="method", y="correlation", hue="method", order=METHOD_ORDER,
                           palette=METHOD_PALETTE, saturation=1, fill=False, inner=None, cut=0, linewidth=0.8,
                           ax=ax, legend=False)
            # unfilled box plots in the method colour (seaborn draws inner boxes in one colour only)
            for i, mm in enumerate(METHOD_ORDER):
                v = subset[mm].dropna()
                q1, med_, q3 = v.quantile([0.25, 0.5, 0.75])
                w_lo = v[v >= q1 - 1.5 * (q3 - q1)].min()
                w_hi = v[v <= q3 + 1.5 * (q3 - q1)].max()
                col = METHOD_PALETTE[mm]
                ax.vlines(i, w_lo, q1, color=col, lw=0.8, zorder=3)
                ax.vlines(i, q3, w_hi, color=col, lw=0.8, zorder=3)
                ax.add_patch(matplotlib.patches.Rectangle((i - 0.08, q1), 0.16, q3 - q1, fill=False, ec=col, lw=0.8,
                                                          zorder=3))
                ax.hlines(med_, i - 0.08, i + 0.08, color=col, lw=1.4, zorder=3)

            # paired lines (sampled subset for readability)
            s = subset.dropna(how="all")
            sample = s.iloc[rng.choice(len(s), size=min(N_SAMPLE, len(s)), replace=False)]
            xs, ys = [], []
            for _, row in sample.iterrows():
                pts = [(i, row[mm]) for i, mm in enumerate(METHODS) if not np.isnan(row[mm])]
                if len(pts) >= 2:
                    xs += [p[0] for p in pts] + [np.nan]
                    ys += [p[1] for p in pts] + [np.nan]
            ax.plot(xs, ys, color="k", alpha=0.05, lw=0.3, zorder=0, rasterized=True)

            # y range per panel (the local measures sit close to 1): data range plus a margin, star above the top
            lo, hi = np.nanmin(subset.values), np.nanmax(subset.values)
            pad = 0.06 * (hi - lo)
            y_star = hi + 1.5 * pad
            ax.set_ylim(lo - pad, hi + 2.5 * pad)
            ticks = matplotlib.ticker.MaxNLocator(3).tick_values(lo, hi)
            ax.set_yticks([t for t in ticks if lo - pad <= t <= 1.0001])

            # winner star
            med = subset.median()
            for mm in med.index[med == med.max()]:
                ax.plot(METHOD_ORDER.index(mm), y_star, marker="*", ms=5, color=WINNER_COLOR,
                        markeredgewidth=0, clip_on=False, zorder=5)

            if lo < 0:
                ax.axhline(0, color="0.6", lw=0.4, zorder=0)
            ax.set_xlabel("")
            ax.set_ylabel(f"{MEASURE_LABELS[m]}\nSpearman \u03c1" if c == 0 else "", fontsize=7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=6, length=2, pad=1)
            if r == 0:
                ax.set_title(ROW_LABELS[g], fontsize=7, pad=8, linespacing=1.1)
            if r == len(measures) - 1:
                ax.set_xticks(range(len(METHOD_ORDER)), [METHOD_LABELS[mm] for mm in METHOD_ORDER], rotation=90,
                              fontsize=6)
            else:
                ax.set_xticks(range(len(METHOD_ORDER)), [])


def make_figure(all_dfs):
    df = all_dfs[(all_dfs["corr_method"] == "spearman") & (all_dfs["node_subset"] == "all")]
    from sphere import sample_uniform_on_unit_sphere
    measures = [m for m in MEASURES if m in set(df["measure"])]

    fig = plt.figure(figsize=(TEXTWIDTH, TEXTWIDTH * 0.97))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 3.6], hspace=0.2, left=0.09, right=0.99, top=0.93, bottom=0.05)
    # a-d: point patterns and the crop
    top = GridSpecFromSubplotSpec(1, 4, outer[0], wspace=0.15)
    v = np.array([1.0, -1.0, 0.6])
    # example point sets with the benchmark's n and kappas; the centres are placed for illustration (in the
    # benchmark they are drawn uniformly at random): one 40 degrees off the view direction, so that the density
    # gradient runs across the disc, and three spread over the visible hemisphere
    rng = np.random.default_rng(1)
    _, e1, e2 = _basis(v)
    vn = v / np.linalg.norm(v)
    examples = []
    for kappas, mus in [([1], [np.cos(np.radians(40)) * vn + np.sin(np.radians(40)) * e1]),
                        ([1, 3, 5], [np.cos(np.radians(50)) * vn + np.sin(np.radians(50)) *
                                     (np.cos(a) * e1 + np.sin(a) * e2) for a in np.radians([150, 270, 30])])]:
        per = N_POINTS // len(kappas)
        centers = [(mu / np.linalg.norm(mu), kappa) for mu, kappa in zip(mus, kappas, strict=True)]
        coords = np.vstack([vonmises_fisher(mu=mu, kappa=kappa).rvs(size=per, random_state=rng)
                            for mu, kappa in centers])
        examples.append((coords, centers))
    sets = [(sample_uniform_on_unit_sphere(N_POINTS, rng=np.random.default_rng(0)), [])] + examples
    densities = [local_density(c) for c, _ in sets]
    vmax = max(np.percentile(d, 99) for d in densities)
    titles = ["Uniform", "Clustered (one center)", "Clustered (three centers)"]
    for k, ((coords, centers), dens, title) in enumerate(zip(sets, densities, titles, strict=True)):
        plot_sphere(fig.add_subplot(top[k]), coords, v, title, dens, vmax, centers=centers)
    plot_crop_schematic(fig.add_subplot(top[3]), v, "Crop")
    panel_title(fig, fig.axes[0], "A", "Data simulation strategy", dx=-0.5, dy=0.12)

    # e: violins (rows: measures, columns: graph settings), f: uniform vs. clustered gain under each column
    bottom = GridSpecFromSubplotSpec(len(measures) + 2, len(ROW_ORDER), outer[1],
                                     height_ratios=[1] * len(measures) + [1.75, 0.42], hspace=0.14, wspace=0.3)
    axes = np.array([[fig.add_subplot(bottom[r, c]) for c in range(len(ROW_ORDER))] for r in range(len(measures))])
    plot_violins(axes, df)
    panel_title(fig, axes[0, 0], "B", "Correlations", dx=-0.5, dy=0.45)
    heat_axes = [fig.add_subplot(bottom[len(measures) + 1, c]) for c in range(len(ROW_ORDER))]
    im = plot_pattern_heatmaps(heat_axes, df)
    heat_axes[2].text(0.5, 1.95, "Difference of median Spearman \u03c1, bosperrus \u2212 raw",
                      transform=heat_axes[2].transAxes, ha="center", va="bottom", fontsize=7)
    heatmap_colorbar(fig, heat_axes[2], im)
    panel_title(fig, heat_axes[0], "C", "Uniform vs. clustered", dx=-0.5, dy=1.85)
    return fig


def panel_title(fig, ax, letter, title, dx, dy):
    """Bold panel letter plus title, placed relative to `ax` (axes coordinates of its top left corner)."""
    t = ax.text(dx, 1 + dy, letter, transform=ax.transAxes, **PANEL_LETTER)
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(ax.transAxes.inverted())
    ax.text(bb.x1 + 0.04, 1 + dy, title, transform=ax.transAxes, fontsize=9, va="bottom", ha="left")
