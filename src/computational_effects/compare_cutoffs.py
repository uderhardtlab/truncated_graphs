"""
Edge-length cutoffs (squidpy `percentile`, Giotto's Delaunay "auto") vs. the uncut graph, paired by image.

Two parts:
  --border-ratio   (heavy: rebuilds every graph; run via jobs/computational_effects_compare_cutoffs.sbatch)
                   model-free check: per image, graph type and measure, mean score of the cells within
                   BORDER_BAND of the hull divided by the mean score of the other cells
                   -> results/computational_effects/mibitof_fits_squidpy/border_ratio.csv
  --hull-bands     (heavy, same job) finer split of the border: per image, graph type and measure, mean score of
                   the convex-hull vertices and of the other cells in distance bands HULL_BANDS (normalised
                   coordinates, as for the fits), each divided by the mean of the cells beyond the last band
                   -> results/computational_effects/mibitof_fits_squidpy/hull_bands.csv
  (default)        (light: reads the fit CSVs written by compute_fits.py, and border_ratio.csv if present)
                   prints and writes cutoff_comparison*.csv next to the fits

Effect strength = (S_border - S_centre) / (S_border + S_centre) of the winning fit (0 for a Constant fit);
"stronger" = larger |effect strength|. Half-life is compared only where both graphs have a non-Constant fit
(a Constant fit sets it to 0).

Run:
    cd truncated_graphs/
    pixi run python src/computational_effects/compare_cutoffs.py
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from bosperrus.distances import distance_to_convex_hull
from compute_fits import (
    BORDER_BAND,
    MEASURES,
    PIXEL_SIZE_UM,
    RESULTS_DIR,
    base_graph_type,
    load_datasets,
    normalise_coords,
    radii_for,
    squidpy_adjacency,
    squidpy_scores,
)
from scipy.spatial import ConvexHull

VARIANTS = ["delaunay_giotto-auto", "delaunay_pct=99", "delaunay_pct=95", "delaunay_pct=90",
            "knn_k=6_pct=95", "knn_k=6_pct=90"]
BASES = sorted({base_graph_type(v) for v in VARIANTS})
RATIO_CSV = RESULTS_DIR / "border_ratio.csv"
HULL_CSV = RESULTS_DIR / "hull_bands.csv"
HULL_BANDS = [0, 0.01, 0.02, 0.05]  # last edge = start of the reference interior
HULL_GRAPHS = ["delaunay", "delaunay_giotto-auto", "knn_k=6", "knn_k=6_pct=95", "radius_cohort_k=6"]
N_BOOT = 2000


# ---------------------------------------------------------------- model-free border/interior ratio (heavy)
def _ratios(args):
    dataset, coords, graph_type = args
    cohort = dataset.split(":")[0]
    A = squidpy_adjacency(coords, graph_type, PIXEL_SIZE_UM.get(cohort))
    scores, _, _ = squidpy_scores(A)
    near = distance_to_convex_hull(normalise_coords(coords)).to_numpy() < BORDER_BAND
    rows = []
    for m in MEASURES:
        s = scores[m].to_numpy(dtype=float)
        inner = s[~near].mean() if (~near).any() else np.nan
        rows.append({"dataset": dataset, "cohort": cohort, "graph_type": graph_type, "measure": m,
                     "border_mean": s[near].mean() if near.any() else np.nan, "interior_mean": inner})
    return rows


def compute_border_ratio():
    datasets = load_datasets()
    tasks = [(ds, c, gt) for gt in BASES + VARIANTS for ds, c in datasets.items()]
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0))) as ex:
        rows = [r for res in ex.map(_ratios, tasks, chunksize=8) for r in res]
    df = pd.DataFrame(rows)
    df["ratio"] = df["border_mean"] / df["interior_mean"]
    df.to_csv(RATIO_CSV, index=False)
    print(f"wrote {RATIO_CSV} ({len(df)} rows)")


def _hull_bands(args):
    dataset, coords, graph_type, radius_px = args
    cohort = dataset.split(":")[0]
    A = squidpy_adjacency(coords, graph_type, PIXEL_SIZE_UM.get(cohort), radius_px)
    scores, _, _ = squidpy_scores(A)
    xy = normalise_coords(coords)
    d = distance_to_convex_hull(xy).to_numpy()
    on_hull = np.zeros(len(xy), dtype=bool)
    on_hull[ConvexHull(xy).vertices] = True
    groups = {"hull": on_hull}
    for lo, hi in zip(HULL_BANDS[:-1], HULL_BANDS[1:], strict=True):
        groups[f"[{lo}, {hi})"] = ~on_hull & (d >= lo) & (d < hi)
    interior = d >= HULL_BANDS[-1]
    rows = []
    for m in MEASURES:
        s = scores[m].to_numpy(dtype=float)
        ref = s[interior].mean() if interior.any() else np.nan
        for name, mask in groups.items():
            rows.append({"dataset": dataset, "cohort": cohort, "graph_type": graph_type, "measure": m,
                         "group": name, "n_cells": int(mask.sum()),
                         "mean": s[mask].mean() if mask.any() else np.nan, "interior_mean": ref})
    return rows


def compute_hull_bands(graph_types=None):
    """All HULL_GRAPHS -> HULL_CSV; a subset (to split the work over several jobs) -> hull_bands_<graph type>.csv
    each (concatenate them to get HULL_CSV)."""
    graph_types = graph_types or HULL_GRAPHS
    datasets = load_datasets()
    tasks = []
    for gt in graph_types:
        radius_px, _ = radii_for(datasets, gt)
        tasks += [(ds, c, gt, radius_px[ds]) for ds, c in datasets.items()]
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0))) as ex:
        rows = [r for res in ex.map(_hull_bands, tasks, chunksize=8) for r in res]
    df = pd.DataFrame(rows)
    df["ratio"] = df["mean"] / df["interior_mean"]
    out = HULL_CSV if set(graph_types) == set(HULL_GRAPHS) else RESULTS_DIR / f"hull_bands_{'+'.join(graph_types)}.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)")
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(df.groupby(["graph_type", "measure", "group"])[["ratio", "n_cells"]].median().unstack("group"))


# ---------------------------------------------------------------- comparison (light)
def load_fits(graph_type):
    df = pd.read_csv(RESULTS_DIR / f"{graph_type}_graph_level_fits.csv", index_col=0)
    df.index.name = "measure"
    df = df.reset_index()
    df["effect"] = df["observed_effect_strength"].fillna(0.0)
    df["has_effect"] = df["best_fit_type"] != "Constant Fit"
    return df.set_index(["dataset", "measure"])


def boot_ci(x, rng):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    meds = np.median(rng.choice(x, size=(N_BOOT, len(x))), axis=1)
    return np.percentile(meds, [2.5, 97.5])


def compare(group_by_cohort=False):
    rng = np.random.default_rng(0)
    ratio = pd.read_csv(RATIO_CSV) if RATIO_CSV.exists() else None
    if ratio is not None:
        ratio = ratio.set_index(["graph_type", "dataset", "measure"])["ratio"]
    rows = []
    for v in VARIANTS:
        base = base_graph_type(v)
        cut, unc = load_fits(v), load_fits(base)
        j = cut.add_suffix("_cut").join(unc.add_suffix("_unc"), how="inner").reset_index()
        groups = j.groupby(["measure", "cohort_cut"]) if group_by_cohort else j.groupby("measure")
        for key, g in groups:
            measure, cohort = key if group_by_cohort else (key, "all")
            d_abs = g["effect_cut"].abs() - g["effect_unc"].abs()
            lo, hi = boot_ci(d_abs, rng)
            both = g["has_effect_cut"] & g["has_effect_unc"]
            d_hl = (g["observed_half_life_cut"] - g["observed_half_life_unc"])[both]
            row = {
                "variant": v, "base": base, "measure": measure, "cohort": cohort, "n_images": len(g),
                "effect_unc_median": g["effect_unc"].median(),
                "effect_cut_median": g["effect_cut"].median(),
                "d_abs_effect_median": d_abs.median(), "d_abs_effect_ci_lo": lo, "d_abs_effect_ci_hi": hi,
                "frac_stronger": (d_abs > 0).mean(),
                "frac_with_effect_unc": g["has_effect_unc"].mean(),
                "frac_with_effect_cut": g["has_effect_cut"].mean(),
                "half_life_unc_median": g.loc[both, "observed_half_life_unc"].median(),
                "half_life_cut_median": g.loc[both, "observed_half_life_cut"].median(),
                "d_half_life_median": d_hl.median(), "n_half_life": int(both.sum()),
                "frac_edges_removed": g["frac_edges_removed_cut"].median(),
                "border_share_removed": g["border_share_removed_cut"].median(),
                "border_share_all": g["border_share_all_cut"].median(),
                "components_unc": g["num_components_unc"].median(),
                "components_cut": g["num_components_cut"].median(),
                "mean_degree_unc": g["mean_degree_unc"].median(),
                "mean_degree_cut": g["mean_degree_cut"].median(),
            }
            if ratio is not None:
                r_cut = ratio.reindex([(v, ds, measure) for ds in g["dataset"]]).to_numpy()
                r_unc = ratio.reindex([(base, ds, measure) for ds in g["dataset"]]).to_numpy()
                # distance of the border/interior ratio from 1 on a log scale: >0 = border deviates more
                d_ratio = np.abs(np.log(r_cut)) - np.abs(np.log(r_unc))
                row.update({"ratio_unc_median": np.nanmedian(r_unc), "ratio_cut_median": np.nanmedian(r_cut),
                            "frac_ratio_further_from_1": np.nanmean(d_ratio > 0)})
            rows.append(row)
    out = pd.DataFrame(rows)
    name = "cutoff_comparison_by_cohort.csv" if group_by_cohort else "cutoff_comparison.csv"
    out.to_csv(RESULTS_DIR / name, index=False)
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--border-ratio", action="store_true", help="compute border_ratio.csv (heavy)")
    parser.add_argument("--hull-bands", action="store_true", help="compute hull_bands.csv (heavy)")
    parser.add_argument("--graph-types", nargs="+", default=None, choices=HULL_GRAPHS,
                        help="with --hull-bands: only these graph types (one CSV each run)")
    args = parser.parse_args()
    if args.border_ratio or args.hull_bands:
        if args.border_ratio:
            compute_border_ratio()
        if args.hull_bands:
            compute_hull_bands(args.graph_types)
    else:
        with pd.option_context("display.width", 250, "display.max_columns", 40, "display.precision", 3):
            print(compare())
            print(compare(group_by_cohort=True))
