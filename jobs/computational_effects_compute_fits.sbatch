#!/bin/bash
# Figure 3 data: AIC fits per MIBI-TOF dataset/graph type.
# One array task per graph type (13 total: delaunay, knn_k=6/10/15, radius_r=20/30um,
# radius_cohort_k=6, and the edge-length cutoff variants delaunay_giotto-auto,
# delaunay_pct=99/95/90, knn_k=6_pct=95/90; radius in µm via PIXEL_SIZE_UM in compute_fits.py), each parallelizing across the
# ~1000 MIBI-TOF datasets internally via compute_fits.py's ProcessPoolExecutor.
# Submit from anywhere with (on tinyfat, no GPU needed):
#   sbatch.tinyfat jobs/computational_effects_compute_fits.sbatch
#
# Results are cached per graph type in results/computational_effects/mibitof_fits_squidpy/ -- delete a CSV there
# to force that graph type to be recomputed; re-submitting this job otherwise
# just no-ops on any graph type whose CSV already exists.
#SBATCH --job-name=figure3-compute-fits
#SBATCH --clusters=tinyfat
#SBATCH --partition=work
#SBATCH --array=0-12
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
# squidpy run (job 1616228): 17-23 min per task; old 11-type run (job 1567343): 29-58 min; 3 h also fits around maintenance windows
#SBATCH --time=03:00:00
#SBATCH --output=jobs/logs/computational_effects_%A_%a.out
#SBATCH --error=jobs/logs/computational_effects_%A_%a.err

set -euo pipefail

GRAPH_TYPES=(delaunay "knn_k=6" "knn_k=10" "knn_k=15" "radius_r=20um" "radius_r=30um" "radius_cohort_k=6"
             "delaunay_giotto-auto" "delaunay_pct=99" "delaunay_pct=95" "delaunay_pct=90"
             "knn_k=6_pct=95" "knn_k=6_pct=90")
GT="${GRAPH_TYPES[$SLURM_ARRAY_TASK_ID]}"

# $0 points at the staged copy of this script in the compute node's spool
# directory, not its original location -- use SLURM's own submit-dir variable.
cd "$SLURM_SUBMIT_DIR"
# stagger task start-up: simultaneous `pixi run` start-ups race on the env
sleep $(( (SLURM_ARRAY_TASK_ID % 7) * 30 ))
echo "Computing graph_type=$GT on $(hostname) with $SLURM_CPUS_PER_TASK cpus"
pixi run python src/computational_effects/compute_fits.py --graph-type "$GT"
