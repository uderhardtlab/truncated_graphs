#!/bin/bash
# Supplementary figure (root cause): retained / new / lost edges after cropping, on the five graph settings of
# Figure 3 -> results/computational_effects/edge_effects/edge_classes.csv (an existing CSV is reused).
#   sbatch --clusters=woody --partition=work jobs/computational_effects_edge_effects.sbatch [--limit 5]
#SBATCH --job-name=edge-effects
#SBATCH --clusters=woody
#SBATCH --partition=work
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=jobs/logs/computational_effects_edge_effects_%j.out
#SBATCH --error=jobs/logs/computational_effects_edge_effects_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
pixi run python src/computational_effects/edge_effects.py "$@"
