#!/bin/bash
#SBATCH --job-name=spvd-airplane-edge50
#SBATCH --partition=12g
#SBATCH --gres=gpu:1,ccc:75
#SBATCH --time=1-12:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Fine-tunes the official SPVD-M on clouds with a fixed share of edge points (d_edge50) and
# scores it; then the control in the same job: the same fine-tuning on uniform clouds
# (d_uniform). Nothing else of SPVD changes. Submitting again resumes the training.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/ML3D/project/tum-ml3d-spvd-flow}/slurm/common.sh"

PROJECT="$(dirname "$REPO_DIR")"
CATEGORY="${CATEGORY:-airplane}"
# The schedule of the official airplane model, also set in the two configs. Step 52 has about
# the noise level of step 100 of the linear schedule.
SCHEDULE=(--schedule warm0.1 --recon-t 52)
PRETRAINED="$PROJECT/checkpoints/spvd_pretrained/Generation/SPVD_M/$CATEGORY.pt"
RUNS="$PROJECT/checkpoints/edges"
NORMALS="$PROJECT/data/normals"
WORKERS="${SLURM_CPUS_ON_NODE:-3}"
TMP_RUNS="/tmp/$USER-smoke-$SLURM_JOB_ID"
mkdir -p "$RUNS" "$NORMALS" "$TMP_RUNS"
echo "commit $(git -C "$REPO_DIR" rev-parse --short HEAD), category $CATEGORY"
nvidia-smi --query-gpu=name,memory.total --format=csv
DATA_DIR="$(extract_shapenet "$CATEGORY")"

train() {  # config, output folder, extra options
    local config="$1" out="$2"; shift 2
    in_container python scripts/train_edges.py --config "configs/edges/$config.json" --categories "$CATEGORY" \
        --data-dir "$DATA_DIR" --normals-dir "$NORMALS" --init "$PRETRAINED" --out "$out" --workers "$WORKERS" "$@"
}
compare() {  # output file, options
    local out="$1"; shift
    in_container python scripts/compare_density.py --categories "$CATEGORY" --data-dir "$DATA_DIR" \
        --normals-dir "$NORMALS" --out "$out" --workers "$WORKERS" "${SCHEDULE[@]}" "$@"
}

echo "=== smoke test"
for c in d_edge50 d_uniform; do train "$c" "$TMP_RUNS/$c" --max-steps 10; done
compare "$TMP_RUNS/smoke.json" --model official="$PRETRAINED" --model edge50="$TMP_RUNS/d_edge50/final.pt" \
    --n 6 --seeds 1 --steps 10 --batch-size 4
echo "=== smoke test OK"

for c in d_edge50 d_uniform; do
    out="$RUNS/$c-$CATEGORY"
    echo "=== training $c $(date)"
    train "$c" "$out"
    echo "=== evaluation $c $(date)"
    if [ "$c" = d_edge50 ]; then
        compare "$out/eval_density.json" --model edge50="$out/final.pt" --model official="$PRETRAINED"
    else
        compare "$out/eval_density.json" --model uniform="$out/final.pt"
    fi
done
echo "=== done $(date)"
