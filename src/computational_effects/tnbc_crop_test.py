"""
TNBC crop test: do edge-length cutoffs help neighbourhood composition while hurting degree?

Keren et al. 2018 TNBC MIBI-TOF (data/keren_tnbc/: label TIFFs p<N>_labeledcellData.tiff + cellData.csv). Only
the typed cells of cellData.csv are used (label 0 and the background label 1 dropped, Keren's filtered cells
dropped); p30 has no cellData entry, so 40 images. Cell type: Group (1 unidentified, 3 endothelial,
4 mesenchymal-like, 5 tumour, 6 keratin+ tumour), immune cells (Group 2) split by immuneGroup (1-12).

Per image, graph type and crop margin m: build the graph on the full image (truth) and on the image cropped by m
on all four sides; the crop's new straight edges make interior cells border cells. For every cell in the crop,
compare its crop neighbourhood with its full-image neighbourhood in the same graph type:
  - tv          total variation distance of the neighbour cell-type proportions (nan if isolated in the crop)
  - tumour_bias crop - full share of tumour (Group 5 + 6) neighbours: the directional, one-sided error
  - jaccard     overlap of the neighbour sets; spurious = share of crop neighbours not in the full graph;
                lost = share of full-graph neighbours missing in the crop
  - rel_degree  (deg_crop - deg_full) / deg_full; d_clustering = clust_crop - clust_full
Means per image x graph type x margin x distance-to-crop-edge bin
-> results/computational_effects/tnbc_crop_test/crop_summary.csv. With m >= 100 µm, all crop cells are at least
m from the original FOV edge, so the full-image graph is a fair reference for them.

Run (on tinyfat via jobs/computational_effects_tnbc_crop_test.sbatch):
    cd truncated_graphs/
    pixi run python src/computational_effects/tnbc_crop_test.py [--limit 2]
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import tifffile
from compute_fits import ROOT, squidpy_adjacency
from scipy import ndimage
from scipy.sparse import csr_matrix

DATA = ROOT / "data" / "keren_tnbc"
OUT = ROOT / "results" / "computational_effects" / "tnbc_crop_test"
PX_UM = 800 / 2048
COHORT_RADII = ROOT / "results" / "computational_effects" / "mibitof_fits_squidpy" / "cohort_radii_k=6.csv"
GRAPHS = ["delaunay", "delaunay_giotto-auto", "delaunay_pct=99", "delaunay_pct=95", "delaunay_pct=90",
          "knn_k=6", "knn_k=6_pct=95", "knn_k=6_pct=90", "radius_cohort_k=6"]
MARGINS_UM = [100, 200]
BINS_UM = [0, 10, 20, 40, 80, np.inf]


def load_sample(sid, cells):
    """Centroids (row, col; px) and cell-type codes of the typed cells of sample sid."""
    im = tifffile.imread(DATA / f"p{sid}_labeledcellData.tiff")
    c = cells[cells.SampleID == sid]
    labels = c.cellLabelInImage.to_numpy()
    coords = np.array(ndimage.center_of_mass(np.ones_like(im, dtype=np.uint8), im, labels))
    ctype = np.where(c.Group == 2, 100 + c.immuneGroup, c.Group).astype(int)
    return coords, ctype, im.shape


def local_clustering(A):
    deg = np.asarray(A.sum(1)).ravel()
    tri = np.asarray((A @ A).multiply(A).sum(1)).ravel() / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(deg > 1, 2 * tri / (deg * (deg - 1)), 0.0)


def crop_task(args):
    sid, graph_type, coords, ctype, shape, radius_px = args
    types = np.unique(ctype)
    onehot = csr_matrix((np.ones(len(ctype)), (np.arange(len(ctype)), np.searchsorted(types, ctype))),
                        shape=(len(ctype), len(types)))
    tumour = np.isin(types, [5, 6])
    A_full = squidpy_adjacency(coords, graph_type, PX_UM, radius_px).astype(float)
    deg_full_all = np.asarray(A_full.sum(1)).ravel()
    clust_full_all = local_clustering(A_full)
    rows = []
    for m_um in MARGINS_UM:
        m = m_um / PX_UM
        lo, hi = np.array([m, m]), np.array(shape) - m
        keep = np.all((coords >= lo) & (coords <= hi), axis=1)
        idx = np.flatnonzero(keep)
        A_crop = squidpy_adjacency(coords[idx], graph_type, PX_UM, radius_px).astype(float)
        F = A_full[idx]                                                   # full-image neighbours of crop cells
        C = csr_matrix((A_crop.data, idx[A_crop.indices], A_crop.indptr), shape=F.shape)  # crop nbrs, full ids
        deg_f, deg_c = deg_full_all[idx], np.asarray(C.sum(1)).ravel()
        inter = np.asarray(C.multiply(F).sum(1)).ravel()
        with np.errstate(invalid="ignore", divide="ignore"):
            P_f = np.asarray((F @ onehot).todense()) / deg_f[:, None]
            P_c = np.asarray((C @ onehot).todense()) / deg_c[:, None]
            per_cell = pd.DataFrame({
                "tv": 0.5 * np.abs(P_c - P_f).sum(1),
                "tumour_bias": P_c[:, tumour].sum(1) - P_f[:, tumour].sum(1),
                "jaccard": inter / (deg_c + deg_f - inter),
                "spurious": np.where(deg_c > 0, 1 - inter / deg_c, np.nan),
                "lost": np.where(deg_f > 0, 1 - inter / deg_f, np.nan),
                "rel_degree": (deg_c - deg_f) / deg_f,
                "d_clustering": local_clustering(A_crop) - clust_full_all[idx],
                "isolated": (deg_c == 0).astype(float),
            })
        dist = np.min(np.concatenate([coords[idx] - lo, hi - coords[idx]], axis=1), axis=1) * PX_UM
        per_cell["bin"] = pd.cut(dist, BINS_UM, right=False).astype(str)
        agg = per_cell.groupby("bin").agg(["mean"]).droplevel(1, axis=1)
        agg["n_cells"] = per_cell.groupby("bin").size()
        agg = agg.reset_index().assign(sample=sid, graph_type=graph_type, margin_um=m_um,
                                       mean_degree_full=deg_full_all.mean())
        rows.append(agg)
    return pd.concat(rows)


def main(limit=None):
    cells = pd.read_csv(DATA / "cellData.csv")
    sids = sorted(s for s in cells.SampleID.unique() if (DATA / f"p{s}_labeledcellData.tiff").exists())
    if limit:
        sids = sids[:limit]
    radius_px = pd.read_csv(COHORT_RADII).set_index("cohort").loc["TNBC_mibitof", "radius_px"]
    samples = {s: load_sample(s, cells) for s in sids}
    tasks = [(s, g, *samples[s], radius_px) for s in sids for g in GRAPHS]
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0))) as ex:
        out = pd.concat(ex.map(crop_task, tasks))
    if limit:
        return out
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "crop_summary.csv", index=False)
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="smoke test: first N images, nothing written")
    args = parser.parse_args()
    res = main(args.limit)
    cols = ["tv", "tumour_bias", "jaccard", "spurious", "lost", "rel_degree", "d_clustering", "isolated", "n_cells"]
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.precision", 3,
                           "display.max_rows", 200):
        print(res.groupby(["margin_um", "graph_type", "bin"])[cols].median())
