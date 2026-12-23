#!/bin/bash
#SBATCH --job-name=spvd-edges-notebook
#SBATCH --partition=12g
#SBATCH --gres=gpu:1,ccc:75
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Executes notebooks/edges_summary.ipynb in place and writes an HTML copy next to it.
# Environment: DATA_DIR   already extracted ShapeNet folder (default: extract it)
#              GPU_SHARE  largest share of the GPU memory to use (default: no limit)
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/ML3D/project/tum-ml3d-spvd-flow}/slurm/common.sh"

PROJECT="$(dirname "$REPO_DIR")"
RUNS="$PROJECT/checkpoints/edges"
OUT="$REPO_DIR/notebooks/edges_data"
mkdir -p "$OUT"
for f in a_normals-chair/eval_{pretrained,trained} c_cascade-chair/eval_{pretrained,cascade} \
         b_edge_data-chair/eval_{pretrained,fraction0,fraction0.3,fraction0.6}; do
    cp "$RUNS/$f.json" "$OUT/$(dirname "$f" | cut -c1)_$(basename "$f").json"
done
cp "$(ls -t "$RUNS"/comparison/results-*.json | head -1)" "$OUT/comparison.json"
DATA_DIR="${DATA_DIR:-$(extract_shapenet chair)}"
in_container env DATA_DIR="$DATA_DIR" NORMALS_DIR="$PROJECT/data/normals" CHECKPOINTS="$PROJECT/checkpoints" \
    ${GPU_SHARE:+GPU_SHARE="$GPU_SHARE"} \
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1500 notebooks/edges_summary.ipynb
in_container jupyter nbconvert --to html notebooks/edges_summary.ipynb
echo "notebook done"
