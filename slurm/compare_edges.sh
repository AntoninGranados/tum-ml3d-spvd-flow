#!/bin/bash
#SBATCH --job-name=spvd-edges-compare
#SBATCH --partition=12g
#SBATCH --gres=gpu:1,ccc:75
#SBATCH --time=1-00:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Final comparison of the official SPVD-M, run (b), run (c) and controls with 8,192
# points. No training. Runs a tiny version first, then the full one.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/ML3D/project/tum-ml3d-spvd-flow}/slurm/common.sh"

PROJECT="$(dirname "$REPO_DIR")"
RUNS="$PROJECT/checkpoints/edges"
OUT="$RUNS/comparison"
mkdir -p "$OUT"
echo "commit $(git -C "$REPO_DIR" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv
DATA_DIR="$(extract_shapenet chair)"

compare() {
    in_container python scripts/compare_edges.py --data-dir "$DATA_DIR" --normals-dir "$PROJECT/data/normals" \
        --official "$PROJECT/checkpoints/spvd_pretrained/Generation/SPVD_M/chair.pt" \
        --edge-data "$RUNS/b_edge_data-chair/final.pt" --cascade "$RUNS/c_cascade-chair/final.pt" \
        --workers "${SLURM_CPUS_ON_NODE:-3}" "$@"
}

echo "=== smoke test"
compare --out "/tmp/$USER-compare-$SLURM_JOB_ID.json" --n-gen 6 --n-recon 4 --seeds 2 --steps 10 --batch-size 4
echo "=== comparison"
compare --out "$OUT/results-$SLURM_JOB_ID.json"
echo "=== done"
