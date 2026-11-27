# correction_benchmark — paper section 5

Sphere ground truth: crop a cap, recompute the graph on the crop, correct, compare with the uncropped graph.

- `sphere.py` (+ `sern.py`) → `results/correction_benchmark/sphere/correlations_seed*.csv`
  (SLURM array: `jobs/correction_benchmark_sphere.sbatch`, one seed per task).
  Since 2026-11-27: the five graph settings of section 4 (Figure 3) and degree / clustering / closeness; the
  detrending baselines are computed in the same run (`sphere_detrend/` is obsolete, archived).
- `sphere.py --no-sern --output-dir ../results/correction_benchmark/sphere_allfits_nosern` → the same crops without
  SERN, with the winning model, buffer fraction and half-life per crop (`--fits smooth` drops the piecewise linear
  model; that run is archived, see notes).
- `buffer_fraction.py` → `results/correction_benchmark/buffer_fraction.csv` (fraction of cap nodes a bosperrus buffer
  would remove, from `sphere_allfits_nosern/`).
- `sphere_paired_stats.py` → `results/correction_benchmark/sphere_paired_stats.csv` (supplementary figure).
- `summarize.py` → `results/correction_benchmark/summary.csv` (`jobs/correction_benchmark_summarize.sbatch`).
- `runtime_scaling.py` → `results/correction_benchmark/runtime_scaling/` (BOSPERRUS vs. SERN scaling).

Figures: `figure_plotting/correction_benchmark/sphere_benchmark.ipynb`, `sphere_paired_stats.ipynb` (supplement).

Results, decisions and to-dos: `../../../notes/correction_benchmark.md`.
