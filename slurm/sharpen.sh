#!/bin/bash
#SBATCH --job-name=spvd-sharpen
#SBATCH --partition=12g
#SBATCH --gres=gpu:1,ccc:75
#SBATCH --time=1-00:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Sharper airplanes with 2,048 points, in one job: smoke test, sampler check (DDIM against
# DDPM) and starting clouds, sharpening stage with 0.07 voxels, the same with 0.1 voxels as
# control, evaluation. Every phase saves its results; submitting again continues.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/ML3D/project/tum-ml3d-spvd-flow}/slurm/common.sh"

PROJECT="$(dirname "$REPO_DIR")"
OFFICIAL="$PROJECT/checkpoints/spvd_pretrained/Generation/SPVD_M/airplane.pt"
RUNS="$PROJECT/checkpoints/edges"
START="$RUNS/d_edge50-airplane/final.pt"
OUT="$RUNS/sharpen-airplane"
NORMALS="$PROJECT/data/normals"
WORKERS="${SLURM_CPUS_ON_NODE:-3}"
TMP_RUNS="/tmp/$USER-smoke-$SLURM_JOB_ID"
mkdir -p "$OUT" "$TMP_RUNS"
echo "commit $(git -C "$REPO_DIR" rev-parse --short HEAD), $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
DATA_DIR="$(extract_shapenet airplane)"

train() {  # config, output folder, extra options
    local config="$1" out="$2"; shift 2
    in_container python scripts/train_edges.py --config "configs/edges/$config.json" --categories airplane \
        --data-dir "$DATA_DIR" --normals-dir "$NORMALS" --init "$START" --out "$out" --workers "$WORKERS" "$@"
}
compare() {  # phase, output folder, options
    local phase="$1" out="$2"; shift 2
    in_container python scripts/compare_sharpen.py --phase "$phase" --data-dir "$DATA_DIR" --normals-dir "$NORMALS" \
        --official "$OFFICIAL" --start "$START" --out "$out" --workers "$WORKERS" "$@"
}

echo "=== smoke test"
for c in e_sharp07 e_sharp10; do train "$c" "$TMP_RUNS/$c" --max-steps 60; done
small=(--n 4 --seeds 1 --batch-size 4)
compare sampler "$TMP_RUNS/out" "${small[@]}"
compare sharpen "$TMP_RUNS/out" "${small[@]}" \
    --model sharp07="$TMP_RUNS/e_sharp07/final.pt" --model sharp10="$TMP_RUNS/e_sharp10/final.pt"
echo "=== smoke test OK $(date)"

echo "=== sampler check and starting clouds $(date)"
compare sampler "$OUT"
for c in e_sharp07 e_sharp10; do
    echo "=== training $c $(date)"
    train "$c" "$OUT/$c"
done
echo "=== evaluation $(date)"
compare sharpen "$OUT" --model sharp07="$OUT/e_sharp07/final.pt" --model sharp10="$OUT/e_sharp10/final.pt"
echo "=== done $(date)"
