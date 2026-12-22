#!/bin/bash
#SBATCH --job-name=spvd-edges
#SBATCH --partition=12g
#SBATCH --gres=gpu:1,ccc:75
#SBATCH --time=3-00:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Trains one configuration of configs/edges, then scores it.
#
#   sbatch --job-name=spvd-edges-a-normals   slurm/train_edges.sh a_normals
#   sbatch --job-name=spvd-edges-b-data      slurm/train_edges.sh b_edge_data
#   STAGE1=<stage-1 final.pt> \
#   sbatch --job-name=spvd-edges-c-cascade   slurm/train_edges.sh c_cascade
#
# Extra arguments go to scripts/train_edges.py. Submit one at a time.
# Before training, every configuration of SMOKE runs for a few steps on the GPU; a
# failure stops the job only if it is the configuration being trained.
# Submitting again with the same RUN name resumes from RUN/last.pt.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/ML3D/project/tum-ml3d-spvd-flow}/slurm/common.sh"

CONFIG="${1:?usage: sbatch slurm/train_edges.sh CONFIG [train_edges.py options]}"; shift
PROJECT="$(dirname "$REPO_DIR")"
CATEGORY="${CATEGORY:-chair}"
# Fine-tune the official SPVD-M checkpoint; INIT= (empty) trains from scratch.
PRETRAINED="$PROJECT/checkpoints/spvd_pretrained/Generation/SPVD_M/$CATEGORY.pt"
INIT="${INIT-$PRETRAINED}"
RUN="${RUN:-$CONFIG-$CATEGORY}"
OUT="$PROJECT/checkpoints/edges/$RUN"
NORMALS="$PROJECT/data/normals"
# The cluster allocates the CPUs from the number of GPUs.
WORKERS="${SLURM_CPUS_ON_NODE:-3}"
SMOKE="${SMOKE-a_normals b_edge_data c_cascade}"
mkdir -p "$OUT" "$NORMALS"

echo "commit $(git -C "$REPO_DIR" rev-parse --short HEAD), config $CONFIG, run folder $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv
DATA_DIR="$(extract_shapenet "$CATEGORY")"

train() {  # config, output folder, extra options
    local config="$1" out="$2"; shift 2
    in_container python scripts/train_edges.py --config "configs/edges/$config.json" \
        --categories "$CATEGORY" --data-dir "$DATA_DIR" --normals-dir "$NORMALS" \
        --init "$INIT" --out "$out" --workers "$WORKERS" "$@"
}

for c in $SMOKE; do
    echo "=== smoke test $c"
    if train "$c" "/tmp/$USER-smoke-$SLURM_JOB_ID/$c" --max-steps 10 "$@"; then echo "=== smoke test $c OK"
    else
        echo "=== smoke test $c FAILED"
        [ "$c" != "$CONFIG" ] || exit 1
    fi
done

# Sampling, stage 2, snapping and every metric on a few clouds, with the smoke-test models.
TMP_RUNS="/tmp/$USER-smoke-$SLURM_JOB_ID"
if [ -f "$TMP_RUNS/a_normals/final.pt" ] && [ -f "$TMP_RUNS/c_cascade/final.pt" ]; then
    echo "=== smoke test evaluation"
    if in_container python scripts/eval_edges.py --categories "$CATEGORY" --data-dir "$DATA_DIR" \
        --normals-dir "$NORMALS" --stage1 "$TMP_RUNS/a_normals/final.pt" --stage2 "$TMP_RUNS/c_cascade/final.pt" \
        --out "$TMP_RUNS/eval.json" --n-recon 4 --n-gen 4 --batch-size 4 --steps 20 --workers "$WORKERS"
    then echo "=== smoke test evaluation OK"; else echo "=== smoke test evaluation FAILED"; fi
fi

echo "=== training $CONFIG"
train "$CONFIG" "$OUT" "$@"

evaluate() {  # name, evaluation options
    local name="$1"; shift
    in_container python scripts/eval_edges.py --categories "$CATEGORY" --data-dir "$DATA_DIR" \
        --normals-dir "$NORMALS" --out "$OUT/eval_$name.json" --n-gen 128 --workers "$WORKERS" "$@"
}

echo "=== evaluation"
evaluate pretrained --stage1 "$PRETRAINED"
if [ "$CONFIG" = c_cascade ]; then
    evaluate cascade --stage1 "${STAGE1:-$PRETRAINED}" --stage2 "$OUT/final.pt"
elif [ "$CONFIG" = b_edge_data ]; then
    for f in 0 0.3 0.6; do evaluate "fraction$f" --stage1 "$OUT/final.pt" --edge-fraction "$f"; done
else
    evaluate trained --stage1 "$OUT/final.pt"
fi
echo "=== done"
