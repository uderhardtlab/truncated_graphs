"""
Edge truncation effects on the squidpy/Giotto graphs of Figure 3 (supplementary figure on the root cause).

For every MIBI-TOF image of compute_fits.load_datasets() (the same 841 images as the fits) and every graph
setting of Figure 3 (GRAPH_TYPES), the graph is built on the whole image, G(V), and again on a crop to the central
3/4 of the cells' bounding box (1/8 margin per side), G(V'), exactly as squidpy/Giotto would build it on the crop
(the percentile / Giotto cutoff is recomputed on the crop's edges). Edges are compared as the undirected union the
measures use (squidpy's kNN adjacency is directed; centrality_scores takes the union):
  - retained          edges of G(V') that are also in G(V)
  - new               edges of G(V') that are not in G(V)
  - lost (crossing)   edges of G(V) from a crop cell to a cell outside the crop
  - lost (internal)   edges of G(V) between two crop cells that are missing from G(V')
Per image: edge counts per class, % new = new / |E(G(V'))|, % lost = lost / (edges of G(V) touching the crop),
median length of new and retained edges, Mann-Whitney p (new vs. retained length, two-sided) and, for kNN, a
one-sided Fisher's exact p for new edges being more often non-reciprocal (only one direction in squidpy's directed
crop graph) than retained ones. p-values are BH-adjusted per graph setting over images.

Writes results/computational_effects/edge_effects/edge_classes.csv (reused if present; delete it to recompute).
Plotted by figure_plotting/computational_effects/edge_effects.ipynb, which also calls crop_edges() for its
example image.

Run (heavy: jobs/computational_effects_edge_effects.sbatch):
    cd truncated_graphs/
    pixi run python src/computational_effects/edge_effects.py [--limit 5]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from compute_fits import ROOT, load_datasets, parse_graph_type, radii_for, squidpy_adjacency
from scipy.sparse import triu
from scipy.stats import fisher_exact, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

OUT_CSV = ROOT / "results" / "computational_effects" / "edge_effects" / "edge_classes.csv"
GRAPH_TYPES = ["delaunay", "delaunay_giotto-auto", "knn_k=6", "knn_k=6_pct=95", "radius_cohort_k=6"]
CROP = (1 / 8, 7 / 8)  # central 3/4 of the bounding box in each direction
CLASSES = ["retained", "new", "lost (crossing)", "lost (internal)"]
COUNT_COL = {"retained": "n_retained", "new": "n_new", "lost (crossing)": "n_lost_crossing",
             "lost (internal)": "n_lost_internal"}


def crop_indices(coords, crop=CROP):
    """Indices of the cells strictly inside the central crop of the cells' bounding box."""
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    a, b = lo + (hi - lo) * crop[0], lo + (hi - lo) * crop[1]
    return np.where(np.all((coords > a) & (coords < b), axis=1))[0]


def _undirected(A, index=None):
    """Upper-triangle edge list (u < v) of the union of directions, in global indices if index is given."""
    U = triu(((A + A.T) > 0).astype(np.int8), 1).tocoo()
    u, v = U.row, U.col
    if index is not None:
        u, v = index[u], index[v]
    return np.sort(np.stack([u, v], axis=1), axis=1)


def _keys(edges, n):
    return edges[:, 0].astype(np.int64) * n + edges[:, 1]


def crop_edges(coords, graph_type, radius_px=None):
    """All edges of G(V') and the edges of G(V) touching the crop, with their class (CLASSES) and length.

    Returns (DataFrame with columns u, v, class, length, reciprocal (kNN only, else NaN), crop indices).
    """
    coords = np.asarray(coords, dtype=float)
    n = len(coords)
    sub = crop_indices(coords)
    directed = parse_graph_type(graph_type)[0] == "knn"
    A_full = squidpy_adjacency(coords, graph_type, radius_px=radius_px)
    A_crop = squidpy_adjacency(coords[sub], graph_type, radius_px=radius_px, directed=directed)

    full = _undirected(A_full)
    in_crop = np.zeros(n, bool)
    in_crop[sub] = True
    touch = full[in_crop[full[:, 0]] | in_crop[full[:, 1]]]
    crossing = in_crop[touch[:, 0]] != in_crop[touch[:, 1]]
    internal = touch[~crossing]
    crop = _undirected(A_crop, index=sub)

    full_k, crop_k = _keys(full, n), _keys(crop, n)
    is_new = ~np.isin(crop_k, full_k)
    lost_int = internal[~np.isin(_keys(internal, n), crop_k)]

    edges = np.concatenate([crop, touch[crossing], lost_int])
    cls = np.concatenate([np.where(is_new, "new", "retained"),
                          np.full(crossing.sum(), "lost (crossing)"), np.full(len(lost_int), "lost (internal)")])
    df = pd.DataFrame({"u": edges[:, 0], "v": edges[:, 1], "class": cls,
                       "length": np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)})
    reciprocal = np.full(len(df), np.nan)  # 1.0 / 0.0 for the crop's kNN edges, NaN otherwise
    if directed:
        # reciprocity of the crop's edges in squidpy's directed crop graph (local indices)
        local = np.full(n, -1)
        local[sub] = np.arange(len(sub))
        D = A_crop.tocsr()
        m = len(crop)
        lu, lv = local[crop[:, 0]], local[crop[:, 1]]
        both = (np.asarray(D[lu, lv]).ravel() > 0) & (np.asarray(D[lv, lu]).ravel() > 0)
        reciprocal[:m] = both
    df["reciprocal"] = reciprocal
    return df, sub


def edge_stats(dataset, coords, graph_type, radius_px=None):
    """One row of per-image statistics (see module docstring)."""
    df, sub = crop_edges(coords, graph_type, radius_px)
    counts = df["class"].value_counts().reindex(CLASSES, fill_value=0)
    n_crop = counts["retained"] + counts["new"]
    n_touch = counts["retained"] + counts["lost (crossing)"] + counts["lost (internal)"]
    new, ret = df[df["class"] == "new"], df[df["class"] == "retained"]
    row = {"dataset": dataset, "cohort": dataset.split(":")[0], "graph_type": graph_type,
           "n_cells": len(coords), "n_cells_crop": len(sub),
           **{COUNT_COL[c]: int(counts[c]) for c in CLASSES},
           "pct_new": 100 * counts["new"] / n_crop if n_crop else np.nan,
           "pct_lost": 100 * (counts["lost (crossing)"] + counts["lost (internal)"]) / n_touch if n_touch else np.nan,
           "pct_lost_crossing": 100 * counts["lost (crossing)"] / n_touch if n_touch else np.nan,
           "pct_lost_internal": 100 * counts["lost (internal)"] / n_touch if n_touch else np.nan,
           "median_length_new": new["length"].median(), "median_length_retained": ret["length"].median(),
           "p_mwu": np.nan, "pct_nonreciprocal_new": np.nan, "pct_nonreciprocal_retained": np.nan,
           "p_fisher": np.nan}
    if len(new) and len(ret):
        row["p_mwu"] = mannwhitneyu(new["length"], ret["length"], alternative="two-sided").pvalue
    if new["reciprocal"].notna().any():
        nr_new, nr_ret = int((new["reciprocal"] == 0).sum()), int((ret["reciprocal"] == 0).sum())
        row["pct_nonreciprocal_new"] = 100 * nr_new / len(new)
        row["pct_nonreciprocal_retained"] = 100 * nr_ret / len(ret)
        table = [[nr_new, len(new) - nr_new], [nr_ret, len(ret) - nr_ret]]
        row["p_fisher"] = fisher_exact(table, alternative="greater")[1]
    return row


def _bh(p):
    out = np.full(len(p), np.nan)
    ok = p.notna().to_numpy()
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def main(limit=None):
    if OUT_CSV.exists():
        return pd.read_csv(OUT_CSV)
    datasets = load_datasets()
    use = dict(list(datasets.items())[:limit]) if limit else datasets
    tasks = []
    for gt in GRAPH_TYPES:
        radius_px, _ = radii_for(use, gt, all_datasets=datasets)
        tasks += [(ds, use[ds], gt, radius_px[ds]) for ds in use]
    rows = []
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0))) as ex:
        futures = [ex.submit(edge_stats, *t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures)):
            rows.append(fut.result())
    df = pd.DataFrame(rows).sort_values(["graph_type", "dataset"]).reset_index(drop=True)
    for col in ["p_mwu", "p_fisher"]:
        df[f"{col}_adj"] = df.groupby("graph_type")[col].transform(_bh)
    if limit:
        print(df.to_string())
        return df
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    return df


def summary(df):
    """Medians/maxima per graph setting, as quoted in the supplement caption."""
    g = df.groupby("graph_type", sort=False)
    ratio = df["median_length_new"] / df["median_length_retained"]
    out = pd.DataFrame({
        "images": g.size(),
        "pct_new_median": g["pct_new"].median(), "pct_new_max": g["pct_new"].max(),
        "pct_lost_median": g["pct_lost"].median(), "pct_lost_max": g["pct_lost"].max(),
        "pct_lost_internal_median": g["pct_lost_internal"].median(),
        "length_ratio_median": ratio.groupby(df["graph_type"]).median(),
        "images_with_new": g["n_new"].apply(lambda x: (x > 0).sum()),
        "mwu_sig": g["p_mwu_adj"].apply(lambda x: (x < 0.05).sum()),
        "mwu_tested": g["p_mwu_adj"].apply(lambda x: x.notna().sum()),
        "fisher_sig": g["p_fisher_adj"].apply(lambda x: (x < 0.05).sum()),
        "fisher_tested": g["p_fisher_adj"].apply(lambda x: x.notna().sum()),
    })
    return out.reindex([gt for gt in GRAPH_TYPES if gt in out.index])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="first N images only, printed, nothing written (smoke test)")
    args = parser.parse_args()
    result = main(args.limit)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary(result).round(3).to_string())
