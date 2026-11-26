"""
Plotting code for figure_plotting/computational_effects/edge_effects.ipynb (supplementary figure: root cause).

Edges after cropping each MIBI-TOF image to its central 3/4, on the five graph settings of Figure 3 (columns in the
same order and naming): retained (grey), new = in the crop's graph but not in the whole image's (red), lost = in the
whole image's graph but not in the crop's (blue; crossing the crop edge, or between two crop cells).
  A: one example image, zoomed to a corner of the crop, per setting (edges recomputed here with
     edge_effects.crop_edges -- one image, seconds).
  B: % new edges per image; C: % lost edges per image (crossing + internal; internal ones marked separately);
  D: median length of new over retained edges per image; E: k-NN only, % non-reciprocal among new vs. retained
     edges (squidpy's directed k-NN graph on the crop).
Data: results/computational_effects/edge_effects/edge_classes.csv (src/computational_effects/edge_effects.py).
Style (fonts, cap(), text width, save_svg) shared with mibitof_fits_helpers.py.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mibitof_fits_helpers import ROOT, TEXT_WIDTH_IN, cap, panel_title, save_svg  # noqa: F401 (re-exported)

sys.path.insert(0, str(ROOT / "src" / "computational_effects"))
from compute_fits import load_datasets  # noqa: E402
from edge_effects import CROP, GRAPH_TYPES, crop_edges  # noqa: E402

RES = ROOT / "results" / "computational_effects"
EDGE_CSV = RES / "edge_effects" / "edge_classes.csv"
RADII_CSV = RES / "mibitof_fits_squidpy" / "cohort_radii_k=6.csv"

# column naming as in Figure 3
SETTING = {
    "delaunay": "Delaunay,\nsquidpy default",
    "delaunay_giotto-auto": "Delaunay,\nGiotto default",
    "knn_k=6": "k-NN, k=6",
    "knn_k=6_pct=95": "k-NN, k=6,\n95$^{th}$ percentile",
    "radius_cohort_k=6": "Radius",
}
# short single-line version for the x axes of B-E
SHORT = {"delaunay": "Delaunay, squidpy", "delaunay_giotto-auto": "Delaunay, Giotto", "knn_k=6": "k-NN, k=6",
         "knn_k=6_pct=95": "k-NN, k=6, 95$^{th}$ pct.", "radius_cohort_k=6": "Radius"}
TITLE = {"B": "New edges", "C": "Lost edges", "D": "Length of new edges", "E": "k-NN reciprocity"}
COLOR = {"retained": "#b5b5b5", "new": "#c0504d", "lost": "#4a7fb5"}
EXAMPLE = "glioma_mibitof:Brainiaqc_R1C2_whole_cell.tiff"  # 9,491 cells
ZOOM = (0.03, 0.09)  # example window around the crop's lower-left corner: fraction of the bounding box outside, inside


def load_edges():
    df = pd.read_csv(EDGE_CSV)
    df["length_ratio"] = df["median_length_new"] / df["median_length_retained"]
    return df


def example_edges(dataset=EXAMPLE):
    """Edge classes of the example image for every setting (quick: one image)."""
    coords = np.asarray(load_datasets()[dataset], dtype=float)
    radius = pd.read_csv(RADII_CSV).set_index("cohort")["radius_px"][dataset.split(":")[0]]
    out = {gt: crop_edges(coords, gt, radius if gt.startswith("radius") else None)[0] for gt in GRAPH_TYPES}
    return coords, out


def _window(coords):
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    span = hi - lo
    corner = lo + span * CROP[0]
    return corner, corner - span * ZOOM[0], corner + span * ZOOM[1], lo + span * CROP[1]


def plot_example(ax, coords, edges, title):
    corner, wlo, whi, crop_hi = _window(coords)
    inside = np.all((coords > wlo) & (coords < whi), axis=1)
    in_crop = np.all((coords > corner) & (coords < crop_hi), axis=1)
    keep = inside[edges["u"]] | inside[edges["v"]]
    e = edges[keep]
    order = [("retained", ["retained"], 0.4), ("lost", ["lost (crossing)", "lost (internal)"], 0.7),
             ("new", ["new"], 0.8)]
    for key, classes, lw in order:
        sub = e[e["class"].isin(classes)]
        segs = np.stack([coords[sub["u"]], coords[sub["v"]]], axis=1)
        ax.add_collection(LineCollection(segs, colors=COLOR[key], linewidths=lw, zorder=2 if key != "retained" else 1,
                                         linestyles="-"))
    ax.scatter(*coords[inside & in_crop].T, s=1.2, c="#333333", lw=0, zorder=3, rasterized=True)
    ax.scatter(*coords[inside & ~in_crop].T, s=1.2, c="#bbbbbb", lw=0, zorder=3, rasterized=True)
    ax.add_patch(Rectangle(corner, *(crop_hi - corner), fill=False, ls="--", lw=0.6, ec="black", zorder=4))
    ax.set_xlim(wlo[0], whi[0])
    ax.set_ylim(wlo[1], whi[1])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=7)


def _strip(ax, df, col, color, rng, marker="o", filled=True, offset=0.0, label=None):
    for i, gt in enumerate(GRAPH_TYPES):
        y = df.loc[df["graph_type"] == gt, col].dropna().to_numpy()
        if not len(y):
            continue
        x = i + offset + rng.uniform(-0.18, 0.18, len(y))
        ax.scatter(x, y, s=1.5, color=color, alpha=0.35, lw=0, rasterized=True,
                   marker=marker)
        ax.hlines(np.median(y), i + offset - 0.28, i + offset + 0.28, color="#222222", lw=1.0, zorder=3)
    if label:
        ax.scatter([], [], s=8, color=color, label=label)


def _xticks(ax, settings=GRAPH_TYPES):
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels([SHORT[gt] for gt in settings], rotation=40, ha="right", rotation_mode="anchor",
                       fontsize=6)
    ax.set_xlim(-0.6, len(settings) - 0.4)


def plot_summary(df, ex_coords, ex_edges):
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 4.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.9, 1.0], hspace=0.5, left=0.07, right=0.99, top=0.885,
                             bottom=0.17)
    top = outer[0].subgridspec(1, 5, wspace=0.08)
    axes_ex = [fig.add_subplot(top[i]) for i in range(5)]
    for ax, gt in zip(axes_ex, GRAPH_TYPES, strict=True):
        plot_example(ax, ex_coords, ex_edges[gt], SETTING[gt])
    handles = [Line2D([], [], color=COLOR[k], lw=1.2, label=cap(k)) for k in ["retained", "new", "lost"]]
    handles.append(Line2D([], [], color="black", ls="--", lw=0.6, label="Crop edge"))
    axes_ex[2].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False)

    bottom = outer[1].subgridspec(1, 4, wspace=0.45, width_ratios=[1, 1, 1, 0.55])
    ax_new, ax_lost, ax_len, ax_rec = (fig.add_subplot(bottom[i]) for i in range(4))

    _strip(ax_new, df, "pct_new", COLOR["new"], rng)
    ax_new.set_ylabel("New edges (% of crop graph)")
    _xticks(ax_new)

    _strip(ax_lost, df, "pct_lost", COLOR["lost"], rng, offset=-0.17, label="All")
    _strip(ax_lost, df, "pct_lost_internal", "#9fb9d6", rng, offset=0.17, label="Between crop cells")
    ax_lost.set_ylabel("Lost edges (% of edges at crop cells)")
    ax_lost.legend(frameon=False, loc="upper left", handletextpad=0.1, borderaxespad=0)
    _xticks(ax_lost)

    with_new = [gt for gt in GRAPH_TYPES if df.loc[df["graph_type"] == gt, "n_new"].sum() > 0]
    sub = df[df["graph_type"].isin(with_new)]
    for i, gt in enumerate(with_new):
        y = sub.loc[sub["graph_type"] == gt, "length_ratio"].dropna().to_numpy()
        ax_len.scatter(i + rng.uniform(-0.18, 0.18, len(y)), y, s=1.5, color=COLOR["new"], alpha=0.35, lw=0,
                       rasterized=True)
        ax_len.hlines(np.median(y), i - 0.28, i + 0.28, color="#222222", lw=1.0, zorder=3)
        q = sub.loc[sub["graph_type"] == gt, "p_mwu_adj"]
        ax_len.text(i, 1.0, f"{(q < 0.05).sum()}/{q.notna().sum()}", transform=ax_len.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=5.5)
    ax_len.set_yscale("log")
    ax_len.yaxis.set_major_locator(plt.FixedLocator([1, 1.5, 2, 3, 4, 6]))
    ax_len.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_len.yaxis.set_minor_locator(plt.NullLocator())
    ax_len.axhline(1, color="#999999", lw=0.5, ls=":", zorder=0)
    ax_len.set_ylabel("Median length, new / retained")
    _xticks(ax_len, with_new)

    knn = [gt for gt in GRAPH_TYPES if gt.startswith("knn")]
    for i, gt in enumerate(knn):
        s = df[df["graph_type"] == gt].dropna(subset=["pct_nonreciprocal_new"])
        for x0, col, color in [(-0.17, "pct_nonreciprocal_retained", COLOR["retained"]),
                               (0.17, "pct_nonreciprocal_new", COLOR["new"])]:
            y = s[col].to_numpy()
            ax_rec.scatter(i + x0 + rng.uniform(-0.1, 0.1, len(y)), y, s=1.5, color=color, alpha=0.4, lw=0,
                           rasterized=True)
            ax_rec.hlines(np.median(y), i + x0 - 0.14, i + x0 + 0.14, color="#222222", lw=1.0, zorder=3)
        q = s["p_fisher_adj"]
        ax_rec.text(i, 1.0, f"{(q < 0.05).sum()}/{q.notna().sum()}", transform=ax_rec.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=5.5)
    ax_rec.set_ylabel("Non-reciprocal edges (%)")
    ax_rec.scatter([], [], s=8, color=COLOR["retained"], label="Retained")
    ax_rec.scatter([], [], s=8, color=COLOR["new"], label="New")
    ax_rec.legend(frameon=False, loc="center", handletextpad=0.1, borderaxespad=0)
    _xticks(ax_rec, knn)

    fig.canvas.draw()
    y_top = 1 - 0.17 / fig.get_figheight()
    cohort, image = EXAMPLE.split(":")
    panel_title(fig, 0.005, y_top, "A",
                title=f"Example: {cohort.split('_')[0]} image {image.removesuffix('_whole_cell.tiff')} "
                      f"({len(ex_coords):,} cells), lower-left corner of the crop")
    for ax, letter in zip([ax_new, ax_lost, ax_len, ax_rec], "BCDE", strict=True):
        panel_title(fig, ax.get_position().x0 - 0.06, ax.get_position().y1 + 0.03, letter, title=TITLE[letter])
    return fig


def caption_numbers(df):
    """Numbers quoted in the supplement caption."""
    g = df.groupby("graph_type")
    out = pd.DataFrame({
        "images": g.size(),
        "new_median_%": g["pct_new"].median(), "new_max_%": g["pct_new"].max(),
        "lost_median_%": g["pct_lost"].median(), "lost_max_%": g["pct_lost"].max(),
        "lost_internal_median_%": g["pct_lost_internal"].median(),
        "lost_internal_max_%": g["pct_lost_internal"].max(),
        "images_with_new": g["n_new"].apply(lambda x: int((x > 0).sum())),
        "length_ratio_median": g["length_ratio"].median(),
        "longer_sig": g["p_mwu_adj"].apply(lambda x: f"{(x < 0.05).sum()}/{x.notna().sum()}"),
        "nonrecip_new_median_%": g["pct_nonreciprocal_new"].median(),
        "nonrecip_retained_median_%": g["pct_nonreciprocal_retained"].median(),
        "asym_sig": g["p_fisher_adj"].apply(lambda x: f"{(x < 0.05).sum()}/{x.notna().sum()}"),
    })
    return out.reindex(GRAPH_TYPES)
