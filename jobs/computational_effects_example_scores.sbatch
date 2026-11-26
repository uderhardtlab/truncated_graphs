#!/bin/bash
# Figure 3 example maps: per-cell scores of one MIBI-TOF image per measure ->
# results/computational_effects/mibitof_fits_squidpy/figure3_examples.csv
#   sbatch.tinyfat jobs/computational_effects_example_scores.sbatch
#SBATCH --job-name=fig3-examples
#SBATCH --clusters=tinyfat
#SBATCH --partition=work
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=jobs/logs/computational_effects_example_scores_%j.out
#SBATCH --error=jobs/logs/computational_effects_example_scores_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
pixi run python src/computational_effects/example_scores.py
