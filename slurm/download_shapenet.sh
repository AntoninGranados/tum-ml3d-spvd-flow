#!/bin/bash
#SBATCH --job-name=spvd-download-shapenet
#SBATCH --partition=data
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Downloads ShapeNetCore.v2.PC15k (the PointFlow version of ShapeNet used by
# SPVD: 15k points per shape, official splits, 55 categories) as a single zip
# into $SHAPENET_ZIP. The zip is NOT extracted: it is ~51k .npy files and the
# home folder allows 100k files. Training jobs extract the categories they
# need into the node's /tmp with `extract_shapenet` (slurm/common.sh).
#
# Source: https://drive.google.com/drive/folders/1MMRp7mMvRj8-tORDaGTJvrAeCMYTWU2j
# (linked from https://github.com/stevenygd/PointFlow). Safe to re-run: a
# complete zip is skipped, a partial download is resumed.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/ML3D/project/tum-ml3d-spvd-flow}/slurm/common.sh"

in_container bash -euo pipefail -c '
ZIP="$0"
FILE_ID=1sw9gdk_igiyyt7MqALyxZhRrtPvAn0sX
SIZE=7650585133   # bytes, as served by Google Drive
mkdir -p "$(dirname "$ZIP")"

if [ -f "$ZIP" ] && [ "$(stat -c %s "$ZIP")" = "$SIZE" ]; then
    echo "OK       $ZIP (already present)"
else
    # gdown is not in the image: install it into the node-local /tmp for this job.
    pip install --quiet --target /tmp/gdown-site gdown
    export PYTHONPATH="/tmp/gdown-site${PYTHONPATH:+:$PYTHONPATH}"
    echo "FETCH    $ZIP"
    python -m gdown --continue "$FILE_ID" -O "$ZIP.part"
    [ "$(stat -c %s "$ZIP.part")" = "$SIZE" ] || { echo "SIZE MISMATCH: $(stat -c %s "$ZIP.part") bytes" >&2; exit 1; }
    mv "$ZIP.part" "$ZIP"
fi

# Check every CRC once and print what the zip contains (nothing is extracted).
python scripts/shapenet_zip.py check "$ZIP"
' "$SHAPENET_ZIP"

ls -lh "$SHAPENET_ZIP"
sha256sum "$SHAPENET_ZIP"
