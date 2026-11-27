"""Buffer vs. correction on the sphere: fraction of the cap's nodes a bosperrus buffer would remove.

Per crop, sphere.py records buffer_fraction = fraction_not_converged of the winning bosperrus fit: the fraction of
nodes closer to the border than the elbow (piecewise linear) or the distance at which a smooth model has reached 95 %
of its total change (0 for the constant model). This script summarises it per graph setting and measure, over all
point sets and per point pattern (uniform / clustered).

Input: results/correction_benchmark/sphere_allfits_nosern/ (sphere.py --no-sern --fits all, same seeds and crops as
sphere/; SERN does not enter the fit). Quoted in main.tex (sphere section): "the closeness fits placed a median of
94--100 % of the nodes within the reach of the boundary effect" (all graphs except the unpruned Delaunay graph).

Run from truncated_graphs/src:
    pixi run python correction_benchmark/buffer_fraction.py
Writes ../results/correction_benchmark/buffer_fraction.csv (printed as well).
"""
from pathlib import Path

import pandas as pd
from load_results import _read

RESULTS = Path(__file__).resolve().parents[2] / "results" / "correction_benchmark"
GRAPHS = ["delaunay", "delaunay_giotto-auto", "knn_k=6", "knn_k=6_pct=95", "radius_k=6"]


def main():
    df = _read(RESULTS / "sphere_allfits_nosern")
    # one row per crop and measure (buffer_fraction is repeated over correlation methods and node subsets)
    df = df[(df["corr_method"] == "spearman") & (df["node_subset"] == "all")].copy()
    df["pattern"] = df["coord_type"].map(lambda c: "uniform" if c == "uniform" else "clustered")
    g = df.groupby(["graph_type", "measure"])["buffer_fraction"]
    out = pd.DataFrame({
        "n_crops": g.size(),
        "q25": g.quantile(0.25), "median": g.median(), "q75": g.quantile(0.75), "max": g.max(),
        **{f"median_{p}": df[df["pattern"] == p].groupby(["graph_type", "measure"])["buffer_fraction"].median()
           for p in ["uniform", "clustered"]},
    }).reindex(GRAPHS, level="graph_type")
    out.to_csv(RESULTS / "buffer_fraction.csv")
    with pd.option_context("display.width", 200):
        print(out.round(3).to_string())


if __name__ == "__main__":
    main()
