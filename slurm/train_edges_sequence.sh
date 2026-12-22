#!/bin/bash
#SBATCH --job-name=spvd-edges-sequence
#SBATCH --partition=12g
#SBATCH --gres=gpu:1,ccc:75
#SBATCH --time=3-00:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Runs several configurations one after another in a single job, for clusters or
# users limited to one job at a time. Each is trained and evaluated as in
# slurm/train_edges.sh; a failure does not stop the next one.
#
#   sbatch --job-name=spvd-edges-c-b slurm/train_edges_sequence.sh c_cascade b_edge_data
set -uo pipefail
REPO_DIR="${REPO_DIR:-/mnt/home/$USER/code/ML3D/project/tum-ml3d-spvd-flow}"
[ $# -gt 0 ] || { echo "usage: sbatch slurm/train_edges_sequence.sh CONFIG [CONFIG ...]" >&2; exit 1; }

failed=()
for config in "$@"; do
    echo "##### $config: start $(date)"
    if SMOKE="$config" bash "$REPO_DIR/slurm/train_edges.sh" "$config"; then echo "##### $config: finished $(date)"
    else
        echo "##### $config: FAILED $(date)"
        failed+=("$config")
    fi
done
[ ${#failed[@]} -eq 0 ] || { echo "failed: ${failed[*]}" >&2; exit 1; }
