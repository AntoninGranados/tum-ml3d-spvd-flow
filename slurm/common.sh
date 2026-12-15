# Shared paths for all job scripts. Source this file, do not execute it.
# Every value can be overridden from the environment.

# Clone of this repository on the cluster.
export REPO_DIR="${REPO_DIR:-/mnt/home/$USER/code/ML3D/project/tum-ml3d-spvd-flow}"
# Container image (outside the repository: it is ~15 GB).
export IMAGE="${IMAGE:-/mnt/home/$USER/code/ML3D/project/envs/spvd.sqsh}"

# Run a command inside the container with /mnt and /tmp mounted, from the
# repository root, with SPVD importable.
in_container() {
    enroot start --root --rw --mount /mnt:mnt --mount /tmp:tmp \
        --env PYTHONPATH="$REPO_DIR/third_party/SPVD" \
        "$IMAGE" bash -c 'cd "$0" && exec "$@"' "$REPO_DIR" "$@"
}
