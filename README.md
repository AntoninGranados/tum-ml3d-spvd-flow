# Installation

Requires CUDA 11.8 (`nvcc`) and gcc <= 11.

1. Environment
```
python3.10 -m venv .venv && source .venv/bin/activate
pip install "setuptools<81" wheel ninja
pip install torch==2.0.0 torchvision==0.15.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r third_party/SPVD/requirements.txt -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
```

2. pclab
```
git clone https://github.com/JohnRomanelis/pclab.git third_party/pclab
pip install --no-build-isolation -e third_party/pclab "numpy<2"
```

3. TorchSparse, which depends on [sparsehash](https://github.com/sparsehash/sparsehash) (`sudo apt-get install libsparsehash-dev`, or build it from source and add its `include` folder to `CPLUS_INCLUDE_PATH`)
```
git clone https://github.com/mit-han-lab/torchsparse.git third_party/torchsparse
pip install --no-build-isolation -e third_party/torchsparse
```
If no GPU is visible while building, set `TORCH_CUDA_ARCH_LIST` to the compute capability of your GPU (e.g. `"8.6"`).

# Sharper edges (experimental)

Optional extras on top of SPVD, all off by default: a normal head, edge-weighted losses and data, an
edge-fraction condition, a stage-2 density cascade and QEF snapping. `third_party/SPVD` is not modified.

| File | Purpose |
|---|---|
| `scripts/train_edges.py` | training; without options it is plain SPVD |
| `scripts/sample_edges.py` | inference: stage 1, stage 2, snapping |
| `scripts/snap_edges.py` | snapping of saved clouds |
| `scripts/eval_edges.py` | edge metrics and CD / EMD / 1-NNA for the variants in `configs/edges/ablation.json` |
| `scripts/compare_edges.py` | final comparison with 8,192-point controls (`slurm/compare_edges.sh`) |
| `notebooks/edges_summary.ipynb` | start here: every experiment in one short notebook (runs without a GPU from saved outputs; `slurm/edges_notebook.sh` regenerates them) |
| `slurm/train_density.sh` | airplanes trained on clouds with exactly 50% edge points, plus a uniform control, scored by `scripts/compare_density.py` |
| `slurm/sharpen.sh` | airplanes, 2,048 points: DDIM against DDPM, then a low-noise sharpening stage with 0.07 voxels and a 0.1 control, scored by `scripts/compare_sharpen.py` |
| `configs/edges/*.json` | `a_normals`, `b_edge_data`, `c_cascade` (training) and `ablation` (inference variants) |
| `slurm/train_edges.sh` | cluster job for one configuration |
| `tests/test_edges_cpu.py` | CPU tests with a stand-in for the sparse backbone, which needs CUDA |

ShapeNet PC15k has no normals or meshes: the labels are normals estimated from the clean
15k-point clouds, without a sign. Each point takes the normal of the flattest nearby PCA plane through it, which keeps
edges sharp; points without such a plane are left out of the normal loss and the edge labels.
