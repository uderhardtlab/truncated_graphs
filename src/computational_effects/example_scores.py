"""
Figure 3 column examples: per-cell scores of one MIBI-TOF image per measure,
for the maps drawn above each measure column of figure_plotting/computational_effects/mibitof_fits.ipynb.

The graph type per measure follows the text (NARRATIVE): the pure loss of neighbours at the border on the
per-cohort radius graph (degree; no spurious long edges), the denser one-sided neighbourhoods of squidpy's default
kNN k=6 (clustering) and the reversed effect of the long hull edges of squidpy's uncut Delaunay (closeness).

The image per measure shows a strong but typical effect: among images with at
least MIN_CELLS cells whose best fit is not Constant and whose effect has the
sign of the cell median, the one closest to the EFFECT_QUANTILE of
|observed_effect_strength| (read from the CSVs written by compute_fits.py).

Writes results/computational_effects/mibitof_fits/figure3_examples.csv
(long format: dataset, node, x, y, measure, graph_type, score).

Run:
    cd truncated_graphs/
    pixi run python src/computational_effects/example_scores.py
"""
import numpy as np
import pandas as pd
from compute_fits import (
    PIXEL_SIZE_UM,
    RESULTS_DIR,
    load_datasets,
    normalise_coords,
    radii_for,
    squidpy_adjacency,
    squidpy_scores,
)

NARRATIVE = {
    "degree": "radius_cohort_k=6",
    "clustering": "knn_k=6",
    "closeness": "delaunay",
}
MIN_CELLS = 2000  # sparser images make poor maps
EFFECT_QUANTILE = 0.9
OUT_CSV = RESULTS_DIR / "figure3_examples.csv"


def pick_example(measure, graph_type):
    """FOV (>= MIN_CELLS cells, effect of the typical sign) whose effect strength is closest to the EFFECT_QUANTILE
    of all FOVs' absolute effect strengths."""
    df = pd.read_csv(RESULTS_DIR / f"{graph_type}_graph_level_fits.csv", index_col=0).loc[measure].set_index("dataset")
    effect = df["observed_effect_strength"].where(df["best_fit_type"] != "Constant Fit", 0)
    sign = np.sign(effect.median())
    pool = df[(df["num_nodes"] >= MIN_CELLS) & (np.sign(effect) == sign)]
    target = effect.abs().quantile(EFFECT_QUANTILE)
    return (pool["observed_effect_strength"].abs() - target).abs().idxmin()


def main():
    """Per-cell scores of the example FOV of every measure -> OUT_CSV."""
    datasets = load_datasets()
    frames = []
    for measure, gt in NARRATIVE.items():
        dataset = pick_example(measure, gt)
        radius_px, _ = radii_for({dataset: datasets[dataset]}, gt, all_datasets=datasets)
        A = squidpy_adjacency(datasets[dataset], gt, PIXEL_SIZE_UM[dataset.split(":")[0]], radius_px[dataset])
        scores, _, _ = squidpy_scores(A)
        coords = normalise_coords(datasets[dataset])
        frames.append(pd.DataFrame({"dataset": dataset, "node": range(len(coords)),
                                    "x": coords[:, 0], "y": coords[:, 1],
                                    "measure": measure, "graph_type": gt, "score": scores[measure].values}))
        print(f"{measure}: {gt}, {dataset}")
    pd.concat(frames).to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}")


if __name__ == "__main__":
    main()
