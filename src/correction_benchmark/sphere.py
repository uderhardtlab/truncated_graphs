"""
sphere.py — Sphere benchmark using the bosperrus Flow class

Evaluates border-effect correction methods (piecewise-linear / exp-saturation
fits and SERN) on synthetic point clouds on the unit sphere.

BOSPERRUS correction variants (all post-processing here; the package stays additive):
  additive (BOSPERRUS default)  S + P - f(d), with f Flow's AIC-best fit and P its plateau
  multiplicative                S * P / f(d)   (NaN where f(d) <= 0)
  log                           s * expm1(BOSPERRUS additive on log1p(S / s)), s = median of S
                                (median of the positive S if that is 0); always defined for S >= 0
P is recovered from BOSPERRUS's own output as P = S_add - S + f(d).

Detrending baselines (no saturation model): S - h(d) + median(S), with h a least-squares line
("linear") or a penalised cubic regression spline (P-spline, 40 equally spaced knots,
second-difference penalty, lambda chosen by GCV) ("spline") of S vs. d.

Graph settings (GRAPH_TYPES) and measures (MEASURES) are those of the MIBI-TOF figure (section 4,
computational_effects/compute_fits.py), with the same names:
  delaunay               Delaunay, no pruning (squidpy default)
  delaunay_giotto-auto   Delaunay without the edges longer than the upper boxplot whisker (Giotto default)
  knn_k=6                k-NN with k = 6 (squidpy default; centralities on the undirected union)
  knn_k=6_pct=95         the same without the directed edges longer than the 95th percentile of all directed
                         edge lengths (squidpy's percentile=95, applied before the union)
  radius_k=6             radius graph, r = mean distance to the 6th nearest neighbour on the whole point set
                         (mean degree ~6, as radius_cohort_k=6); the same r is used for the crop graph
Edge lengths for the cutoffs are geodesic. Until 2026-11-26 the benchmark used delaunay / delaunay_pruned /
knn and rnn with k = 5, 10, 15 and five measures (results/archive/correction_benchmark_pre_section4_graphs/).

Graphs are recomputed on the crop, as when a proximity graph is built on an imaged region.
Delaunay on the crop uses a stereographic projection from the cap's antipode, i.e. the spherical
Delaunay without the hull facets that triangulate the empty hole.
"delaunay_pruned" additionally drops edges longer than the upper boxplot whisker of the edge
lengths, as Giotto's createSpatialNetwork(maximum_distance_delaunay="auto") does.
All methods are correlated on the same nodes (finite in every method).  All graph
construction, centrality computation, distance calculation, fitting and
evaluation now delegate to the bosperrus package via the Flow class.
"""

import os
from time import time

import numpy as np
import pandas as pd
from bosperrus import (
    ConstantFit,
    ExponentialSaturationFit,
    Flow,
    MichaelisMentenFit,
    PiecewiseLinearFit,
    construct_graph,
)
from bosperrus.centrality_measures import compute_centrality_measures
from scipy.interpolate import BSpline
from scipy.spatial import ConvexHull, Delaunay, cKDTree
from scipy.stats import pearsonr, spearmanr, vonmises_fisher
from sern import surrogate_ensemble_gt
from tqdm import trange

os.environ["OMP_NUM_THREADS"] = "8"

# Rheinwalt et al. 2012 use 1000 surrogates, but their Fig. 2 shows reliability
# barely improves after ~400 -- the cheapest size their own analysis supports
NUMBER_OF_SERNS = 400
RUN_SERN = True  # --no-sern: skip the surrogates (SERN columns NaN), e.g. to add cheap methods to an existing run
N_JOBS = -1  # joblib: use all available cores on whatever machine this runs on
N_OF_RUNS = 100
# --fits: model set of the bosperrus fits (Flow.flow(fits=...)); "all" is the package default
FIT_SETS = {"all": [ConstantFit, PiecewiseLinearFit, ExponentialSaturationFit, MichaelisMentenFit],
            "smooth": [ConstantFit, ExponentialSaturationFit, MichaelisMentenFit]}
FITS = FIT_SETS["all"]

# the three measures squidpy provides, as in the MIBI-TOF figure (section 4)
MEASURES = ["degree", "closeness", "clustering"]
CORRELATION_METHODS = {"pearson": pearsonr, "spearman": spearmanr}

# "affected" = nearest quartile of crop nodes to the border, by distance_to_cap
# -- a purely geometric criterion (independent of any fitted correction model
# and of the raw/corrected values themselves) meant to isolate where border
# truncation actually biases a score, rather than diluting the correlation
# with the majority of untouched interior nodes.
AFFECTED_QUANTILE = 0.25

OUTPUT_DIR = "../results/correction_benchmark/sphere"
GRAPH_TYPES = ["delaunay", "delaunay_giotto-auto", "knn_k=6", "knn_k=6_pct=95", "radius_k=6"]
K = 6  # k-NN k (squidpy default); radius graph: r = mean distance to the k-th neighbour


def knn_radius(coords, k):
    """Mean (Euclidean) distance to the k-th nearest neighbour: an rNN with this radius has a mean degree of
    about k (as computational_effects/compute_fits.py)."""
    dist, _ = cKDTree(coords).query(coords, k=k + 1)  # column 0 is the point itself
    return float(dist[:, k].mean())


def sample_uniform_on_unit_sphere(n, rng=None):
    """Uniform sampling on S² via cylindrical projection."""
    if rng is None:
        rng = np.random.default_rng()
    u = rng.uniform(-1, 1, n)
    theta = rng.uniform(0, 2 * np.pi, n)
    r = np.sqrt(1 - u ** 2)
    return np.column_stack((r * np.cos(theta), r * np.sin(theta), u))


def sample_von_mises_fisher(n, kappas, rng=None):
    """Clustered sampling on S² via von Mises–Fisher mixture."""
    if rng is None:
        rng = np.random.default_rng()
    if len(kappas) == 1:
        mu = sample_uniform_on_unit_sphere(1, rng=rng)[0]
        return vonmises_fisher(mu=mu, kappa=kappas[0]).rvs(size=n, random_state=rng)
    per_cluster = n // len(kappas)
    return np.vstack([
        sample_von_mises_fisher(per_cluster, [k], rng=rng) for k in kappas
    ])


def _spherical_delaunay_edges(coords):
    """Geodesic Delaunay triangulation via convex hull on unit-sphere coords."""
    hull = ConvexHull(coords)
    edges = set()
    for simplex in hull.simplices:
        edges.add(frozenset((simplex[0], simplex[1])))
        edges.add(frozenset((simplex[1], simplex[2])))
        edges.add(frozenset((simplex[2], simplex[0])))
    return edges


def _stereographic_delaunay_edges(coords, pole):
    """Planar Delaunay of unit-sphere coords projected stereographically from `pole` (a point not in the set).

    Projection preserves circles, so this equals the spherical Delaunay minus the facets whose empty
    circumcircle contains `pole` -- for a crop with pole = cap antipode, the facets filling the hole.
    """
    pole = pole / np.linalg.norm(pole)
    a = np.array([1.0, 0, 0]) if abs(pole[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(pole, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(pole, e1)
    denom = 1 - coords @ pole
    xy = np.column_stack((coords @ e1, coords @ e2)) / denom[:, None]
    edges = set()
    for simplex in Delaunay(xy).simplices:
        edges.add(frozenset((simplex[0], simplex[1])))
        edges.add(frozenset((simplex[1], simplex[2])))
        edges.add(frozenset((simplex[2], simplex[0])))
    return edges


def _prune_long_edges(coords, edges):
    """Drop edges longer (geodesically) than the upper boxplot whisker, as Giotto's maximum_distance_delaunay="auto"."""
    edges = list(edges)
    u, v = np.array([tuple(e) for e in edges]).T
    length = np.arccos(np.clip(np.einsum("ij,ij->i", coords[u], coords[v]), -1.0, 1.0))
    q1, q3 = np.percentile(length, [25, 75])
    whisker = length[length <= q3 + 1.5 * (q3 - q1)].max()
    return {e for e, keep in zip(edges, length <= whisker, strict=True) if keep}


def _knn_percentile_edges(coords, k, pct):
    """Directed k-NN edges (u, v) without those longer (geodesically) than the pct-th percentile of all n*k directed
    edge lengths, as squidpy's spatial_neighbors(n_neighs=k, percentile=pct)."""
    dist, idx = cKDTree(coords).query(coords, k=k + 1)  # column 0 is the point itself
    length = 2 * np.arcsin(np.clip(dist[:, 1:] / 2, 0, 1))  # chord -> geodesic
    keep = length <= np.percentile(length, pct)
    u = np.repeat(np.arange(len(coords)), k)
    return {(int(a), int(b)) for a, b in zip(u[keep.ravel()], idx[:, 1:].ravel()[keep.ravel()], strict=True)}


def get_edge_list(coords, edge_type, r=None, pole=None):
    """Edges of graph setting `edge_type` (GRAPH_TYPES). `r`: radius of radius_k=<k>; `pole`: for a crop, the cap
    antipode (only used by Delaunay); None for the full sphere."""
    if edge_type in ("delaunay", "delaunay_giotto-auto"):
        edges = _spherical_delaunay_edges(coords) if pole is None else _stereographic_delaunay_edges(coords, pole)
        return _prune_long_edges(coords, edges) if edge_type == "delaunay_giotto-auto" else edges
    # For k-NN / radius we can reuse bosperrus graph construction directly,
    # because in 3-D Euclidean space the ordering of Euclidean distances
    # equals the ordering of geodesic distances on the unit sphere.
    if edge_type == f"knn_k={K}":
        return construct_graph(coords, "knn", k=K)
    if edge_type == f"knn_k={K}_pct=95":
        return _knn_percentile_edges(coords, K, 95)
    if edge_type == f"radius_k={K}":
        return construct_graph(coords, "rnn", r=r)
    raise ValueError(f"Unknown edge type: {edge_type}")


def crop_cap(coords, cap_radius, rng=None, return_center=False):
    """Cap of geodesic radius cap_radius around a random point: indices inside, their distance to the cap border
    (Series indexed by node) and, with return_center, the centre."""
    if rng is None:
        rng = np.random.default_rng()
    center = coords[rng.choice(len(coords))]
    dot = np.clip(coords @ center, -1.0, 1.0)
    geo_dist_to_center = np.arccos(dot)
    inside = np.where(geo_dist_to_center <= cap_radius)[0]
    dist_to_border = cap_radius - geo_dist_to_center[inside]
    dist = pd.Series(dist_to_border, index=inside, name="distance_to_cap")
    return (inside, dist, center) if return_center else (inside, dist)


def median_scale(S):
    """Pseudocount scale for the log variant: median of S, or median of the positive S if that is 0."""
    s = float(np.nanmedian(S))
    return s if s > 0 else float(np.nanmedian(S[S > 0]))


LOG_SCALES = {"log": median_scale}
DETREND_KINDS = ["linear", "spline"]


def log_correction(distances, S, s):
    """BOSPERRUS additive correction of y = log1p(S / s), back-transformed to s * expm1(y_corr)."""
    bf = Flow.from_distances_and_scores(distances=distances.reset_index(drop=True),
                                        scores=pd.DataFrame({"y": np.log1p(S.to_numpy(float) / s)}))
    bf.flow(score_names=["y"], fits=FITS)
    return pd.Series(s * np.expm1(bf.observations["BOSPERRUS corrected y"].to_numpy()), index=S.index)


PSPLINE_LAMBDAS = np.logspace(-2, 8, 51)  # penalty weights searched by GCV


def pspline_gcv(x, y, n_knots=40, lams=PSPLINE_LAMBDAS, return_path=False):
    """Cubic P-spline (equally spaced knots, second-difference penalty) with lambda minimising GCV.

    Used instead of scipy's make_smoothing_spline, whose GCV search down to lambda -> 0 fails
    ("ill-posed") for thousands of closely spaced distances. For lambda > 0 the system is positive definite.
    n_knots = 40 is an uncritical choice (the penalty sets the smoothness; cf. Ruppert 2002's min(n_unique/4, 35)).
    return_path: also return a DataFrame of lambda, edf, GCV and the coefficients per lambda.
    """
    t = np.r_[[x.min()] * 3, np.linspace(x.min(), x.max(), n_knots), [x.max()] * 3]
    B = BSpline.design_matrix(x, t, 3).toarray()
    D = np.diff(np.eye(B.shape[1]), 2, axis=0)
    BtB, Bty, P = B.T @ B, B.T @ y, D.T @ D
    path = []
    for lam in lams:
        A = BtB + lam * P
        c = np.linalg.solve(A, Bty)
        edf = np.trace(np.linalg.solve(A, BtB))
        gcv = len(y) * np.sum((y - B @ c) ** 2) / (len(y) - edf) ** 2
        path.append({"lam": lam, "edf": edf, "gcv": gcv, "coef": c})
    path = pd.DataFrame(path)
    spline = BSpline(t, path.loc[path["gcv"].idxmin(), "coef"], 3)
    return (spline, path) if return_path else spline


def detrend_correction(distances, S, kind):
    """S - h(d) + median(S), h fitted to the finite S: a line ("linear") or a GCV P-spline ("spline")."""
    d = distances.to_numpy(float)
    y = S.to_numpy(float)
    ok = np.isfinite(y)
    if kind == "linear":
        h = np.polyval(np.polyfit(d[ok], y[ok], 1), d)
    else:
        h = pspline_gcv(d[ok], y[ok])(d)
    return pd.Series(y - h + np.nanmedian(y), index=S.index)


def get_bosperrus_corrections(crop_coords, edges, measures, distances, log_scales=None):
    """Raw scores plus additive / multiplicative / log-variant corrections (one log column per entry of log_scales),
    and per measure the winning model of the additive fit, the fraction of nodes a bosperrus buffer would remove
    (fraction_not_converged: closer to the border than d_95, or the elbow) and the observed half-life (dicts)."""
    log_scales = LOG_SCALES if log_scales is None else log_scales
    scores = compute_centrality_measures(edges, N=len(crop_coords), measures=list(measures))
    bf = Flow.from_distances_and_scores(
        distances=distances.reset_index(drop=True),
        scores=scores,
    )
    # A measure that succeeded on the global graph can still fail on this
    # particular local crop (e.g. pagerank on a disconnected/edgeless
    # sub-sample) -- compute_centrality_measures already warns and just omits
    # it rather than raising, so only fit whatever actually came back instead
    # of the full requested `measures`.
    bf.flow(score_names=list(scores.columns), fits=FITS)
    for m in scores.columns:
        bf.observations[f"BOSPERRUS multiplicative {m}"] = multiplicative_correction(bf, m)
        S = bf.observations[m].astype(float)
        for name, scale_fn in log_scales.items():
            bf.observations[f"BOSPERRUS {name} {m}"] = log_correction(distances, S, scale_fn(S))
        for kind in DETREND_KINDS:
            bf.observations[f"{kind} detrended {m}"] = detrend_correction(bf.observations["distance_to_cap"], S, kind)
    bf.observations["degree"] = bf.observations["degree"].astype(int)
    info = {m: {"best_fit": type(f).__name__, "buffer_fraction": f.fraction_not_converged,
                "half_life": f.observed_half_life} for m, f in bf.best_fits.items()}
    return bf.observations, info


def multiplicative_correction(bf, m):
    """S * P / f(d) with Flow's best fit f for score m and its plateau P (see module docstring)."""
    S = bf.observations[m].astype(float)
    S_add = bf.observations[f"BOSPERRUS corrected {m}"]
    f_d = pd.Series(bf.best_fits[m].predict(bf.observations["distance_to_cap"].to_numpy()), index=S.index)
    P = float((S_add - S + f_d).median())
    return S * (P / f_d.where(f_d > 0))


def get_sern_median(crop_coords, local_edges, measures):
    """Per-node SERN surrogate median of each measure on the crop graph (sqrt(#edges) distance bins)."""
    n_bins = int(np.sqrt(len(local_edges)))
    sern_median = surrogate_ensemble_gt(
        coords=crop_coords,
        edge_list=local_edges,
        n_bins=n_bins,
        measures=list(measures),
        n_surrogates=NUMBER_OF_SERNS,
        n_jobs=N_JOBS,
    )
    # no int cast on degree: the ensemble median can be x.5, and truncating it
    # would bias the boundary-effect estimate down
    return pd.DataFrame(sern_median)


def _corr(corr_fn, x, y, ok=None):
    """Correlation over the nodes in `ok` (default: where both are finite)."""
    if ok is None:
        ok = np.isfinite(x.to_numpy(float)) & np.isfinite(y.to_numpy(float))
    return corr_fn(x[ok], y[ok]).statistic if ok.sum() > 2 else np.nan


def process_coords(coords, edge_type, cap_radii, r=None, rng=None):
    """One point set and graph type: global centralities, then per cap radius a crop, all corrections on the crop
    graph, and the correlation of each with the uncropped centralities (all crop nodes and the border-near
    quartile). Returns a DataFrame with one row per measure, correlation method and node subset."""
    N = len(coords)

    # --- global graph & centralities ---
    global_edges = get_edge_list(coords, edge_type, r=r)
    global_centralities = pd.DataFrame(
        compute_centrality_measures(global_edges, N, MEASURES)
    )
    measures = global_centralities.columns
    all_correlations = []

    for cap_radius in cap_radii:
        crop, distances, center = crop_cap(coords, cap_radius, rng=rng, return_center=True)
        crop_coords = coords[crop]

        local_edges = get_edge_list(crop_coords, edge_type, r=r, pole=-center)
        BOSPERRUS_results, best_fits = get_bosperrus_corrections(crop_coords, local_edges, measures, distances)
        if RUN_SERN:
            sern_median = get_sern_median(crop_coords, local_edges, measures)
        else:
            sern_median = pd.DataFrame(np.nan, index=range(len(crop_coords)), columns=measures)

        # A measure that succeeded on the global graph can still fail on this
        # particular local crop (e.g. pagerank on a disconnected/edgeless
        # sub-sample, or a SERN surrogate draw that happened to omit it) --
        # only carry forward whichever measures are actually present on both
        # sides for this cap_radius, rather than assuming all of `measures`.
        cap_measures = [m for m in measures if m in BOSPERRUS_results.columns and m in sern_median.columns]

        # --- assemble result frame ---
        def sorted_cols(df, prefix="", measures=cap_measures):
            """The columns of `measures` (optionally "<prefix> <measure>"), rows and columns sorted."""
            cols = [f"{prefix} {m}" if prefix else m for m in measures]
            return df[cols].sort_index(axis=0).sort_index(axis=1)

        results = pd.concat(
            {
                "original": sorted_cols(global_centralities.loc[crop]).reset_index(drop=True),
                "crop": sorted_cols(BOSPERRUS_results),
                "distance": BOSPERRUS_results["distance_to_cap"],
                "BOSPERRUS_corrections": sorted_cols(BOSPERRUS_results, "BOSPERRUS corrected"),
                "BOSPERRUS_multiplicative": sorted_cols(BOSPERRUS_results, "BOSPERRUS multiplicative"),
                "BOSPERRUS_log": sorted_cols(BOSPERRUS_results, "BOSPERRUS log"),
                **{f"{kind}_detrended": sorted_cols(BOSPERRUS_results, f"{kind} detrended") for kind in DETREND_KINDS},
                "sern": sorted_cols(sern_median),
                "sern_corrected": sorted_cols(BOSPERRUS_results) - sorted_cols(sern_median),
            },
            axis=1,
        )

        # --- correlations ---
        # Both Pearson and Spearman: Rheinwalt et al. 2012 validate SERN
        # correction via Spearman's rank correlation, not Pearson, since
        # centrality distributions are typically skewed/tied rather than
        # linearly related; keeping Pearson alongside it for comparison.
        #
        # Also split by node_subset ("all" vs "affected"): correlating over
        # every crop node dilutes the comparison with untouched interior
        # nodes, especially now that only the bigger cap_radius is used, so
        # "affected" restricts to the nearest AFFECTED_QUANTILE of nodes to
        # the border -- a geometric criterion, independent of either
        # correction method's fit and of the raw/corrected values themselves,
        # so it can't bias the comparison toward whichever method it favors.
        dist = results["distance"]["distance_to_cap"]
        node_subsets = {
            "all": pd.Series(True, index=results.index),
            "affected": dist <= dist.quantile(AFFECTED_QUANTILE),
        }

        for corr_name, corr_fn in CORRELATION_METHODS.items():
            for subset_name, subset_mask in node_subsets.items():
                sub = results[subset_mask]
                keys = ["crop", "corrected", "mult", "log", *DETREND_KINDS, "sern", "crop_sern", "n_excluded"]
                rows = {k: [] for k in keys}

                for m in cap_measures:
                    cols = {
                        "original": sub["original"][m], "crop": sub["crop"][m],
                        "corrected": sub["BOSPERRUS_corrections"][f"BOSPERRUS corrected {m}"],
                        "mult": sub["BOSPERRUS_multiplicative"][f"BOSPERRUS multiplicative {m}"],
                        "log": sub["BOSPERRUS_log"][f"BOSPERRUS log {m}"],
                        **{kind: sub[f"{kind}_detrended"][f"{kind} detrended {m}"] for kind in DETREND_KINDS},
                        "sern": sub["sern_corrected"][m], "sern_values": sub["sern"][m],
                    }
                    # same nodes for every method: the multiplicative variant is NaN where f(d) <= 0,
                    # and closeness can be NaN for isolated nodes
                    # (without SERN, its all-NaN columns are left out of the mask)
                    ok = np.logical_and.reduce([np.isfinite(c.to_numpy(float)) for key, c in cols.items()
                                                if RUN_SERN or key not in ("sern", "sern_values")])
                    for key in ["crop", "corrected", "mult", "log", *DETREND_KINDS]:
                        rows[key].append(_corr(corr_fn, cols["original"], cols[key], ok))
                    rows["sern"].append(_corr(corr_fn, cols["original"], cols["sern"], ok) if RUN_SERN else np.nan)
                    rows["crop_sern"].append(
                        _corr(corr_fn, cols["crop"], cols["sern_values"], ok) if RUN_SERN else np.nan)
                    rows["n_excluded"].append(int((~ok).sum()))

                correlations = pd.DataFrame(index=cap_measures)
                correlations["original vs. on crop"] = rows["crop"]
                correlations["original vs. BOSPERRUS corrected on crop"] = rows["corrected"]
                correlations["original vs. BOSPERRUS multiplicative on crop"] = rows["mult"]
                correlations["original vs. BOSPERRUS log on crop"] = rows["log"]
                for kind in DETREND_KINDS:
                    correlations[f"original vs. {kind} detrended on crop"] = rows[kind]
                correlations["original vs. SERN corrected on crop"] = rows["sern"]
                correlations["on crop vs. SERN values"] = rows["crop_sern"]
                correlations["n_excluded"] = rows["n_excluded"]
                for col in ["best_fit", "buffer_fraction", "half_life"]:
                    correlations[col] = [best_fits.get(m, {}).get(col) for m in cap_measures]
                correlations["cap_radius"] = cap_radius
                correlations["corr_method"] = corr_name
                correlations["node_subset"] = subset_name
                mult = sub["BOSPERRUS_multiplicative"]
                correlations["n_mult_nan"] = [int(mult[f"BOSPERRUS multiplicative {m}"].isna().sum())
                                              for m in cap_measures]
                all_correlations.append(correlations)
    return pd.concat(all_correlations)


def main(n_runs=N_OF_RUNS, n=5000, n_surrogates=NUMBER_OF_SERNS, output_dir=OUTPUT_DIR, seed=None, run_sern=True,
         fits="all"):
    """n_runs runs (seeds seed, seed + 1, ...): three point patterns x all graph types, one CSV per run."""
    global NUMBER_OF_SERNS, RUN_SERN, FITS
    NUMBER_OF_SERNS = n_surrogates
    RUN_SERN = run_sern
    FITS = FIT_SETS[fits]
    os.makedirs(output_dir, exist_ok=True)

    for run in trange(n_runs):
        # run seed = seed + run; also seeds the legacy global RNG that sern.py draws its surrogate seeds from
        run_seed = None if seed is None else seed + run
        rng = np.random.default_rng(run_seed)
        if run_seed is not None:
            np.random.seed(run_seed)
        all_correlations = []

        coord_configs = [
            ("uniform", sample_uniform_on_unit_sphere(n=n, rng=rng)),
            ("kappa=1", sample_von_mises_fisher(n=n, kappas=[1], rng=rng)),
            ("kappa=1,3,5", sample_von_mises_fisher(n=n, kappas=[1, 3, 5], rng=rng)),
        ]

        for coord_type, coords in coord_configs:
            for edge_type in GRAPH_TYPES:
                r = knn_radius(coords, K) if edge_type.startswith("radius") else None
                corr = process_coords(coords=coords, edge_type=edge_type,
                                      cap_radii=[2],  # bigger cap only -- see jobs/correction_benchmark_sphere.sbatch
                                      r=r, rng=rng)
                corr["k"] = K if "k=" in edge_type else np.nan
                corr["radius"] = r if r is not None else np.nan
                corr["graph_type"] = edge_type
                corr["coord_type"] = coord_type
                corr["n"] = n
                all_correlations.append(corr)

        out = pd.concat(all_correlations)
        out["seed"] = run_seed
        name = f"correlations_seed{run_seed}.csv" if run_seed is not None else f"correlations_{time()}.csv"
        out.to_csv(os.path.join(output_dir, name))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-runs", type=int, default=N_OF_RUNS,
                         help="Number of outer repetitions to run (default: N_OF_RUNS). "
                              "Each run writes its own timestamped CSV, so this can be "
                              "used to split the full N_OF_RUNS across a SLURM array, "
                              "one chunk per task.")
    parser.add_argument("--n", type=int, default=5000,
                         help="Points per sphere sample (default: 5000). Lower for a "
                              "cheap smoke test.")
    parser.add_argument("--n-surrogates", type=int, default=NUMBER_OF_SERNS,
                         help=f"SERN ensemble size (default: {NUMBER_OF_SERNS}). Lower "
                              "for a cheap smoke test.")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR,
                         help=f"Where to write result CSVs (default: {OUTPUT_DIR}). "
                              "Use a separate directory for smoke tests so toy-scale "
                              "output doesn't mix into the real dataset.")
    parser.add_argument("--seed", type=int, default=None,
                         help="Base RNG seed; run i uses seed + i (default: unseeded). "
                              "The SLURM array passes its task id.")
    parser.add_argument("--no-sern", action="store_true",
                         help="Skip the SERN surrogates (SERN columns NaN). The crops are unchanged, since SERN "
                              "draws from the separate legacy global RNG. Used for the detrending-only run "
                              "(results/correction_benchmark/sphere_detrend/, merged by load_results.py).")
    parser.add_argument("--fits", choices=list(FIT_SETS), default="all",
                         help="bosperrus model set: all (package default) or smooth (without the piecewise linear "
                              "model; results/correction_benchmark/sphere_smooth/, run with --no-sern)")
    args = parser.parse_args()
    main(n_runs=args.n_runs, n=args.n, n_surrogates=args.n_surrogates, output_dir=args.output_dir,
         seed=args.seed, run_sern=not args.no_sern, fits=args.fits)
