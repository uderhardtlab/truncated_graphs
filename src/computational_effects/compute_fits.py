"""
Figure 3 data pipeline: BOSPERRUS fits on all MIBI-TOF images, on squidpy's graphs and measures.

Graphs are built exactly as `sq.gr.spatial_neighbors` builds them (generic coordinates, raw pixel units):
  - delaunay       Delaunay triangulation, no pruning (squidpy's default for delaunay=True)
  - knn_k=<k>      kNN without self; k = 6 is squidpy's default n_neighs
  - radius_r=<r>um radius graph with r in µm, converted to pixels per cohort (PIXEL_SIZE_UM)
  - radius_cohort_k=<k>
                   radius graph with one fixed radius per cohort: the median over the cohort's images of the
                   mean distance to the k-th nearest neighbour (self excluded), so the mean degree is ~k in
                   every cohort; k = 6 matches squidpy's kNN default. Radii are written to
                   cohort_radii_k=<k>.csv next to the fits.
Edge-length cutoffs the tools offer (the only parameters that act on long border edges):
  - <graph>_pct=<p>     squidpy's `percentile`: drop edges longer than the p-th percentile of the image's
                        edge lengths (computed by squidpy on its stored, for kNN directed, distances)
  - delaunay_giotto-auto
                        Giotto's default Delaunay network (maximum_distance = "auto", minimum_k = 0): drop
                        edges longer than the upper boxplot whisker of the edge lengths, i.e. the largest
                        length <= upper hinge + 1.5 * (upper - lower hinge), Tukey hinges as R's fivenum
                        (GiottoClass R/spatial_structures.R, grDevices::boxplot.stats(...)$stats[5])
  For these, frac_edges_removed is the share of the uncut graph's edges dropped, and border_share_removed /
  border_share_all the share of removed / all uncut edges with an endpoint within BORDER_BAND of the hull.
squidpy's kNN adjacency is directed; its centrality_scores builds nx.Graph(A), which keeps an edge if
either direction exists, so the graph used here is the undirected union.

Measures are the per-cell versions of what squidpy's centrality_scores computes per cell type:
  - degree     (group_degree_centrality; squidpy's 1/(n-1) normalisation is constant per image, left out)
  - clustering (average_clustering = mean of the per-cell local clustering)
  - closeness  (group_closeness_centrality) in networkx's convention: on a disconnected graph,
               (r-1)/sum(d) * (r-1)/(n-1) with r = size of the cell's component (Wasserman-Faust),
               0 for isolated cells. Computed from graph-tool's per-component closeness.

Border distance: distance to the convex hull of the image's cells, on coordinates scaled isotropically so
the longer side is 1 (as in the earlier runs; half-life and effect strength don't depend on the scale).

Writes per-image fit quality to results/computational_effects/mibitof_fits_squidpy/<graph_type>_graph_level_fits.csv.
Results are cached; delete a CSV to force recomputation.

Run (heavy: on tinyfat via jobs/computational_effects_compute_fits.sbatch):
    cd truncated_graphs/
    pixi run python src/computational_effects/compute_fits.py --graph-type knn_k=6 [--limit 5]
"""
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import squidpy as sq
from bosperrus import Flow
from bosperrus.centrality_measures import compute_centrality_measures
from bosperrus.distances import distance_to_convex_hull
from scipy.sparse import coo_matrix, triu
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent

MEASURES    = ["degree", "clustering", "closeness"]
RADII_UM    = [20, 30]
GRAPH_TYPES = (["delaunay", "knn_k=6", "knn_k=10", "knn_k=15"] + [f"radius_r={r}um" for r in RADII_UM]
               + ["radius_cohort_k=6"]
               + ["delaunay_giotto-auto"] + [f"delaunay_pct={p}" for p in (99, 95, 90)]
               + [f"knn_k=6_pct={p}" for p in (95, 90)])
BORDER_BAND = 0.05  # border band for the cutoff statistics, in normalised units (longer image side = 1)

# µm per pixel of each cohort's segmentation images (key = dataset prefix before ':'); sources and
# quotes in notes/computational_effects.md ("MIBI-TOF data"). Radius graphs refuse to run while a value is None.
PIXEL_SIZE_UM = {
    # BioImage Archive S-BIAD1579 (Piyadasa et al.): (800 µm)^2 at 2048 px, or (400 µm)^2 at 1024 px
    "glioma_mibitof":       800 / 2048,
    # Keren et al. 2018, Cell (data: Angelo-lab Dropbox folder): 800 µm at 2048 x 2048 px (cohort data)
    "TNBC_mibitof":         800 / 2048,
    # McCaffrey et al. 2022, Nat Immunol (Mendeley 10.17632/dr5fkgtrb6.4): 500 µm at 1024 x 1024 px
    # (sarcoidosis FOVs: 450 µm -- check none of the 23 images is sarcoidosis)
    "tuberculosis_mibitof": 500 / 1024,
}

COORDS_PICKLE = ROOT / "mibitof_coords" / "coords.pickle"
BACKGROUND_NODES = ROOT / "mibitof_coords" / "tnbc_background_nodes.csv"
RESULTS_DIR   = ROOT / "results" / "computational_effects" / "mibitof_fits_squidpy"


def normalise_coords(coordinates):
    """Shift to the origin and scale the longer side to 1 -- isotropic: one factor
    for both axes, no stretching."""
    lo, hi = coordinates.min(axis=0), coordinates.max(axis=0)
    return (coordinates - lo) / (hi - lo).max()


EXCLUDED_COHORTS = (
    # 35 squidpy Visium demo samples, despite the pickle's name: spots on a regular grid, unlike organic
    # MIBI-TOF cell centroids; they measurably skew border-effect sign/direction on sparse graphs.
    "sq_visium",
    # Liu, Bosse et al. 2022 (Lab Invest) reproducibility TMA: 165 images = serial sections of the same
    # 21 cores, i.e. the same tissue counted several times; FOV size in µm also not published.
    "tma_controls_mibitof",
)


def load_datasets(coords_pickle=COORDS_PICKLE):
    """MIBI-TOF cell centroids per FOV from the coordinate pickle (EXCLUDED_COHORTS, one FOV and the TNBC
    background nodes left out)."""
    with open(coords_pickle, "rb") as f:
        datasets = pickle.load(f)
    datasets.pop("glioma_mibitof:CHOP_907_R1C6_whole_cell.tiff", None)
    datasets = {k: v for k, v in datasets.items() if k.split(":")[0] not in EXCLUDED_COHORTS}
    # TNBC: drop the node get_mibitof() made from Keren's background label 1 (tnbc_background_nodes.py)
    for r in pd.read_csv(BACKGROUND_NODES).itertuples():
        if r.dataset in datasets:
            c = np.asarray(datasets[r.dataset])
            fake = (c[:, 0] == r.row) & (c[:, 1] == r.col)
            assert fake.sum() == 1, r.dataset
            datasets[r.dataset] = c[~fake]
    return datasets


def cohort_radii(datasets, k):
    """Radius in pixels per cohort: median over the cohort's images of the mean distance to the k-th nearest
    neighbour (self excluded). Images with <= k cells are skipped."""
    per_image = {}
    for ds, c in datasets.items():
        c = np.asarray(c, dtype=float)
        if len(c) > k:
            per_image.setdefault(ds.split(":")[0], []).append(cKDTree(c).query(c, k=k + 1)[0][:, k].mean())
    return {cohort: float(np.median(v)) for cohort, v in per_image.items()}


def parse_graph_type(graph_type):
    """'knn_k=6_pct=95' -> ('knn', {'k': '6', 'pct': '95'}); bare tokens map to True."""
    family, *tokens = graph_type.split("_")
    return family, dict(t.split("=", 1) if "=" in t else (t, True) for t in tokens)


def base_graph_type(graph_type):
    """The uncut graph type of a cutoff variant ('knn_k=6_pct=95' -> 'knn_k=6'), else graph_type itself."""
    return "_".join(t for t in graph_type.split("_") if not (t.startswith("pct=") or t == "giotto-auto"))


def giotto_auto_threshold(lengths):
    """Upper boxplot whisker as R's grDevices::boxplot.stats(lengths)$stats[5] (coef 1.5, fivenum hinges)."""
    x = np.sort(np.asarray(lengths, dtype=float))
    n = len(x)
    n4 = np.floor((n + 3) / 2) / 2
    d = np.array([n4, n + 1 - n4]) - 1  # 0-based positions of the lower and upper hinge
    lo, hi = 0.5 * (x[np.floor(d).astype(int)] + x[np.ceil(d).astype(int)])
    return x[x <= hi + 1.5 * (hi - lo)].max()


def squidpy_adjacency(coordinates, graph_type, pixel_size_um=None, radius_px=None, directed=False):
    """Symmetric 0/1 adjacency (union of directions, no self-loops) from sq.gr.spatial_neighbors on raw pixels.
    radius_cohort_k=<k> graphs need the cohort's radius in pixels (radius_px, from cohort_radii).
    directed=True returns squidpy's adjacency as stored (directed for kNN) instead of the union."""
    adata = ad.AnnData(obs=pd.DataFrame(index=[str(i) for i in range(len(coordinates))]),
                       obsm={"spatial": np.asarray(coordinates, dtype=float)})
    family, opts = parse_graph_type(graph_type)
    if family == "delaunay":
        kwargs = {"delaunay": True}
    elif family == "knn":
        kwargs = {"n_neighs": int(opts["k"])}
    elif family == "radius" and "cohort" in opts:
        if radius_px is None:
            raise ValueError("radius_px missing -- compute it with cohort_radii")
        kwargs = {"radius": float(radius_px)}
    elif family == "radius":
        if pixel_size_um is None:
            raise ValueError("pixel size unknown -- fill in PIXEL_SIZE_UM")
        kwargs = {"radius": float(opts["r"].removesuffix("um")) / pixel_size_um}
    else:
        raise ValueError(f"unknown graph type {graph_type!r}")
    if "pct" in opts:
        kwargs["percentile"] = float(opts["pct"])
    sq.gr.spatial_neighbors(adata, coord_type="generic", **kwargs)
    A = adata.obsp["spatial_connectivities"]
    if directed:
        if "giotto-auto" in opts:
            raise ValueError("directed=True is for squidpy's own graphs only")
        A = (A > 0).astype(np.int8)
        A.setdiag(0)
        A.eliminate_zeros()
        return A.tocsr()
    A = ((A + A.T) > 0).astype(np.int8)
    A.setdiag(0)
    A.eliminate_zeros()
    A = A.tocsr()
    if "giotto-auto" in opts:
        if family != "delaunay":
            raise ValueError("giotto-auto is Giotto's Delaunay default only")
        D = adata.obsp["spatial_distances"]
        D = D.maximum(D.T).tocsr()
        U = triu(A, 1).tocoo()
        lengths = np.asarray(D[U.row, U.col]).ravel()  # one length per undirected edge, as Giotto's network
        keep = lengths <= giotto_auto_threshold(lengths)
        K = coo_matrix((np.ones(keep.sum(), dtype=np.int8), (U.row[keep], U.col[keep])), shape=A.shape)
        A = ((K + K.T) > 0).astype(np.int8).tocsr()
    return A


def cutoff_stats(coordinates, A_cut, graph_type, pixel_size_um, radius_px, border_distance):
    """Share of the uncut graph's edges removed by the cutoff, and how much of that sits at the border."""
    A_base = squidpy_adjacency(coordinates, base_graph_type(graph_type), pixel_size_um, radius_px)
    base = triu(A_base, 1).tocoo()
    kept = np.asarray(A_cut[base.row, base.col]).ravel() > 0
    near = np.asarray(border_distance)[:, None] < BORDER_BAND
    at_border = (near[base.row, 0] | near[base.col, 0])
    removed = ~kept
    return {
        "frac_edges_removed":   removed.mean() if len(kept) else np.nan,
        "border_share_removed": at_border[removed].mean() if removed.any() else np.nan,
        "border_share_all":     at_border.mean() if len(kept) else np.nan,
    }


def squidpy_scores(A):
    """Per-cell degree, clustering and networkx-convention closeness on adjacency A."""
    n = A.shape[0]
    rows, cols = triu(A, 1).nonzero()
    edges = {frozenset((int(i), int(j))) for i, j in zip(rows, cols, strict=True)}
    scores = compute_centrality_measures(edges, N=n, measures=MEASURES)
    # graph-tool: (r-1)/sum(d) within the component (nan if isolated); networkx scales by (r-1)/(n-1)
    _, labels = connected_components(A, directed=False)
    comp_size = np.bincount(labels)[labels]
    closeness = np.nan_to_num(scores["closeness"].to_numpy(dtype=float), nan=0.0)
    scores["closeness"] = closeness * (comp_size - 1) / max(n - 1, 1)
    return scores, len(edges), int(labels.max() + 1)


def fit_dataset(dataset, coordinates, graph_type, radius_px=None):
    """Border-effect fits (all MEASURES) of one FOV for one graph type: Flow.fit_quality plus graph size."""
    cohort = dataset.split(":")[0]
    try:
        A = squidpy_adjacency(coordinates, graph_type, PIXEL_SIZE_UM.get(cohort), radius_px)
        scores, num_edges, num_components = squidpy_scores(A)
        flow = Flow.from_coords_and_scores(
            coordinates=normalise_coords(coordinates),
            distance_fn=distance_to_convex_hull,
            scores=scores,
        )
        flow.flow()
        stats = {}
        if base_graph_type(graph_type) != graph_type:
            stats = cutoff_stats(coordinates, A, graph_type, PIXEL_SIZE_UM.get(cohort), radius_px,
                                 distance_to_convex_hull(normalise_coords(coordinates)))
    except ValueError as e:
        print(f"  skip {dataset}: {e}")
        return pd.DataFrame()
    result = flow.fit_quality.T
    result["dataset"]        = dataset
    result["cohort"]         = cohort
    result["num_nodes"]      = len(coordinates)
    result["num_edges"]      = num_edges
    result["mean_degree"]    = 2 * num_edges / len(coordinates)
    result["num_components"] = num_components
    result["radius_px"]      = radius_px
    for key, value in stats.items():
        result[key] = value
    return result


def radii_for(datasets, graph_type, all_datasets=None):
    """Per-dataset radius in pixels for radius_cohort_k=<k> graphs (cohort radii from all_datasets, default
    datasets), else None for every dataset. Returns (per-dataset dict, per-cohort table or None)."""
    if not graph_type.startswith("radius_cohort_k="):
        return dict.fromkeys(datasets), None
    k = int(graph_type.removeprefix("radius_cohort_k="))
    radii = cohort_radii(all_datasets if all_datasets is not None else datasets, k)
    table = pd.DataFrame({"cohort": list(radii), "k": k, "radius_px": list(radii.values())})
    table["radius_um"] = [r * PIXEL_SIZE_UM.get(c, np.nan) for c, r in radii.items()]
    return {ds: radii[ds.split(":")[0]] for ds in datasets}, table


def compute_fits(datasets, graph_type):
    """Fits of all FOVs for one graph type, in parallel; cached as <graph_type>_graph_level_fits.csv."""
    out_csv = RESULTS_DIR / f"{graph_type}_graph_level_fits.csv"
    if out_csv.exists():
        return pd.read_csv(out_csv)
    radius_px, table = radii_for(datasets, graph_type)
    if table is not None:
        print(table.to_string(index=False))
        table.to_csv(RESULTS_DIR / f"cohort_radii_k={table['k'].iloc[0]}.csv", index=False)
    if graph_type.startswith("radius_"):
        missing = sorted({ds.split(":")[0] for ds in datasets} - {k for k, v in PIXEL_SIZE_UM.items() if v})
        if missing:
            raise SystemExit(f"{graph_type}: pixel size missing for {missing}; fill in PIXEL_SIZE_UM")
    print(f"computing fits: {graph_type} …")
    dfs = []
    # len(os.sched_getaffinity(0)) respects SLURM's --cpus-per-task (os.cpu_count() reports the whole node).
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0))) as ex:
        futures = {ex.submit(fit_dataset, ds, datasets[ds], graph_type, radius_px[ds]): ds for ds in datasets}
        for fut in tqdm(as_completed(futures), total=len(futures)):
            dfs.append(fut.result())
    result = pd.concat(dfs)
    result.to_csv(out_csv)
    return result


def main(graph_types=GRAPH_TYPES, coords_pickle=COORDS_PICKLE, limit=None):
    """Fits for every graph type in graph_types; returns them concatenated.
    limit: only the first `limit` images (smoke test; nothing is cached)."""
    datasets = load_datasets(coords_pickle)
    if limit is not None:
        subset = dict(list(datasets.items())[:limit])
        frames = []
        for gt in graph_types:
            radius_px, table = radii_for(subset, gt, all_datasets=datasets)
            if table is not None:
                print(table.to_string(index=False))
            frames += [fit_dataset(ds, c, gt, radius_px[ds]).assign(graph_type=gt) for ds, c in subset.items()]
        return pd.concat(frames)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for gt in graph_types:
        df = compute_fits(datasets, gt)
        df["graph_type"] = gt
        frames.append(df)
    return pd.concat(frames)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph-type", choices=GRAPH_TYPES, default=None,
                        help="Compute only this graph type (default: all, sequentially). "
                             "Useful for parallelizing across a SLURM array, one task per type.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Smoke test: fit only the first N images and print the result (nothing written).")
    args = parser.parse_args()
    out = main(graph_types=[args.graph_type] if args.graph_type else GRAPH_TYPES, limit=args.limit)
    if args.limit is not None:
        with pd.option_context("display.width", 200, "display.max_columns", 12):
            print(out[["dataset", "graph_type", "best_fit_type", "observed_effect_strength",
                       "observed_half_life", "mean_degree", "num_components"]])
