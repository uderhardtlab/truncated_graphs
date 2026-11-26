#!/bin/bash
# TNBC crop test (composition vs degree under edge-length cutoffs):
# results/computational_effects/tnbc_crop_test/crop_summary.csv. Pass --limit N for a smoke test.
#   sbatch.tinyfat jobs/computational_effects_tnbc_crop_test.sbatch [--limit 2]
#SBATCH --job-name=tnbc-crop-test
#SBATCH --clusters=tinyfat
#SBATCH --partition=work
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/computational_effects_tnbc_crop_%j.out
#SBATCH --error=jobs/logs/computational_effects_tnbc_crop_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
pixi run python src/computational_effects/tnbc_crop_test.py "$@"
