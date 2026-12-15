#!/bin/bash
#SBATCH --job-name=spvd-download-pretrained
#SBATCH --partition=data
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# Downloads the official SPVD generation checkpoints (sizes S/M/L, categories
# airplane/car/chair, 1.6 GB) from the authors' Google Drive folder
# https://drive.google.com/drive/folders/1pLkapwySaJrv1eJmOCt62eRrgTY-DCo2
# into $CKPT_DIR. Runs on the data partition because head limits file sizes.
# Safe to re-run: files with the right checksum are skipped.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/ML3D/project/tum-ml3d-spvd-flow}/slurm/common.sh"

export CKPT_DIR="${CKPT_DIR:-/mnt/home/$USER/code/ML3D/project/checkpoints/spvd_pretrained/Generation}"

in_container bash -euo pipefail -c '
CKPT_DIR="$0"
# gdown is not in the image: install it into the node-local /tmp for this job.
pip install --quiet --target /tmp/gdown-site gdown
export PYTHONPATH="/tmp/gdown-site${PYTHONPATH:+:$PYTHONPATH}"

# fetch <google drive file id> <file> <sha256>
fetch() {
    local id="$1" file="$CKPT_DIR/$2" expected="$3"
    mkdir -p "$(dirname "$file")"
    if [ -f "$file" ] && [ "$(sha256sum "$file" | cut -d" " -f1)" = "$expected" ]; then
        echo "OK       $2 (already present)"; return
    fi
    echo "FETCH    $2"
    python -m gdown --quiet "$id" -O "$file.part"
    local actual; actual="$(sha256sum "$file.part" | cut -d" " -f1)"
    [ "$actual" = "$expected" ] || { echo "CHECKSUM MISMATCH for $2: got $actual" >&2; exit 1; }
    mv "$file.part" "$file"
    echo "OK       $2"
}

fetch 1XQDK-cNF9KpW7yLkme2C7ax4c0NRXn91 SPVD_S/airplane.pt cdf9f4559120ac070eeab545c53d3ffc7456864980d81f1b16e99f72884881a0
fetch 1EUKetfN9GoqTiPb7Trng1CFWzVA_oQSF SPVD_S/car.pt      538a4bf5933177bf05d6985e58d4872c6f9b58cd0e603bcf8b8aa71d6f51e062
fetch 1VBU_FLd9NfGIy1eeLMwdmP6u8hkdTw5r SPVD_S/chair.pt    d1451db09488f3ab4bd1d57434045f2a3a725abe7cd4f2de5fbabc67c7bef5ce
fetch 1Mxzp5l0q2Wekbh0QqQ8GYIUWHNcYuEGq SPVD_M/airplane.pt b8e8efb98214da82654a28b4a9b91e816544688c59e9313425d3b9b506593969
fetch 1pjfAJKqKcB8wr7St9VvzHl1gc2yFW-3b SPVD_M/car.pt      d22f58ed097e318a4a6afd1c1f665c7d810ffc9fd09739f054055699e398788e
fetch 1ay2j5BEeUHUzDhXVCL0ZQqDh1RCH0QNN SPVD_M/chair.pt    9b22dc996ef86d1fa947ca7b041bf870948d4a2601c86709addf4c85237b941d
fetch 1eOtR4vUdPR4iNXOQjQ9VAf1v7V7BX_tC SPVD_L/airplane.pt 3a059aa9526fdcbed81db3bf2f5b19b663e88a371bf4832f94d7bfa2f4155657
fetch 1yj5KPz_6Eod05jE3pxIqVesy_Pk3p1I1 SPVD_L/car.pt      589c6d85205bb0f0202c35edc9d93bca00b575185b6bfa2ad7d8a56867c1bac0
fetch 1j0CU-80fxyPSzE-60UH9wsIQEl-Ku3xT SPVD_L/chair.pt    7a9852057c547b2def6bc387b7fb09345ef4d46ad5aa64071fd7a24298887770
' "$CKPT_DIR"
ls -lhR "$CKPT_DIR"
