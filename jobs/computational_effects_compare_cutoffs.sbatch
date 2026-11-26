#!/bin/bash
# Model-free check for the edge-length cutoff comparison: border/interior score ratio per image, graph type
# (uncut delaunay/knn_k=6 + the 6 cutoff variants) and measure -> results/computational_effects/
# mibitof_fits_squidpy/border_ratio.csv. Then `compare_cutoffs.py` without flags (light) uses it.
#   sbatch.tinyfat jobs/computational_effects_compare_cutoffs.sbatch [--border-ratio] [--hull-bands]
# (no arguments = --border-ratio)
#SBATCH --job-name=fig3-cutoff-checks
#SBATCH --clusters=tinyfat
#SBATCH --partition=work
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/computational_effects_cutoff_checks_%j.out
#SBATCH --error=jobs/logs/computational_effects_cutoff_checks_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
pixi run python src/computational_effects/compare_cutoffs.py ${@:---border-ratio}
