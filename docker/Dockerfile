# Runtime environment for SPVD (+ flow matching) on the CAMP cluster.
# The image only contains the environment. Code and data are mounted from /mnt
# at run time, so code changes never require a rebuild. Build context: the
# repository root (see slurm/build_image.sh and .dockerignore).
#
# SPVD was tested with torch 2.0 / CUDA 11.8. We use torch 2.3 / CUDA 12.1
# because it supports every GPU of the cluster (incl. RTX 4090 and H200) and
# the same base image already runs on the cluster for P3DCV.
FROM docker.io/pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential libsparsehash-dev libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt \
 && pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.3.0+cu121.html

# No GPU is visible during the build, so the CUDA extensions are compiled for
# an explicit list of architectures: RTX 20xx / TITAN RTX / RTX 5000 (7.5),
# RTX 3090 / A5000 (8.6), RTX 4090 (8.9), H200 (9.0). Jobs request ccc:75 to
# stay off the TITAN X / Xp nodes.
ENV TORCH_CUDA_ARCH_LIST="7.5 8.6 8.9 9.0" \
    FORCE_CUDA=1 \
    MAX_JOBS=4

# torchsparse 2.1 (mit-han-lab), pinned commit.
RUN pip install --no-build-isolation \
        "git+https://github.com/mit-han-lab/torchsparse.git@385f5ce8718fcae93540511b7f5832f4e71fd835"

# pclab: helper library of the SPVD authors, pinned commit. Its setup.py needs
# pkg_resources, hence --no-build-isolation with the image's setuptools.
# pclab depends on fastprogress, whose newest release needs fastcore 2.x;
# fastprogress 1.0.3 keeps SPVD's pin fastcore==1.5.43.
RUN pip install --no-build-isolation \
        "git+https://github.com/JohnRomanelis/pclab.git@4f1db3d822054ee25bb3720606f54e34e7b923c0" \
        "fastcore==1.5.43" "fastprogress==1.0.3"

# Chamfer distance and EMD (CUDA extensions shipped with SPVD). Installed as
# the top-level modules `chamfer` and `emd_cuda`, which SPVD imports.
COPY third_party/SPVD/metrics/chamfer_dist /tmp/chamfer_dist
COPY third_party/SPVD/metrics/PyTorchEMD /tmp/PyTorchEMD
RUN pip install --no-build-isolation /tmp/chamfer_dist \
 && pip install --no-build-isolation /tmp/PyTorchEMD \
 && rm -rf /tmp/chamfer_dist /tmp/PyTorchEMD
