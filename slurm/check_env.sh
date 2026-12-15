#!/bin/bash
#SBATCH --job-name=spvd-check-env
#SBATCH --partition=12g
# ccc is the CUDA compute capability of the node times ten; the image is
# compiled for 7.5 and newer, so ccc:75 keeps the job off TITAN X / Xp nodes.
#SBATCH --gres=gpu:1,ccc:75
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Smoke test: starts the container on a GPU node, imports every dependency and
# runs SPVD forward/backward plus the Chamfer and EMD kernels on the GPU.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/ML3D/project/tum-ml3d-spvd-flow}/slurm/common.sh"

nvidia-smi --query-gpu=name,memory.total --format=csv
in_container python scripts/check_env.py
