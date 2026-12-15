"""Checks the SPVD environment on a GPU: imports, model forward/backward, metrics.

Run from the repository root with third_party/SPVD on PYTHONPATH
(slurm/check_env.sh does both). Ends with `environment OK`.
"""
import importlib
import time

import numpy as np
import torch

for name in ["torch", "torchvision", "torchsparse", "torch_scatter", "torch_geometric",
             "timm", "fastcore", "open3d", "pclab", "torcheval", "trimesh", "sklearn",
             "h5py", "chamfer", "emd_cuda"]:
    mod = importlib.import_module(name)
    print(f"{name:16s} {getattr(mod, '__version__', '')}")

assert torch.cuda.is_available(), "no GPU visible"
print("GPU:", torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
dev = torch.device("cuda")

from torchsparse import SparseTensor
from torchsparse.utils.collate import sparse_collate_fn
from torchsparse.utils.quantize import sparse_quantize

from models.ddpm_unet_attn import SPVUnet
from metrics.evaluation_metrics import compute_all_metrics

# SPVD-S configuration from the SPVD README, on two random point clouds.
torch.manual_seed(0)
np.random.seed(0)
samples = []
for _ in range(2):
    pts = np.random.randn(2048, 3).astype(np.float32)
    coords = pts - pts.min(0, keepdims=True)
    coords, idx = sparse_quantize(coords, 1e-5, return_index=True)
    samples.append({"input": SparseTensor(coords=torch.tensor(coords, dtype=torch.int),
                                          feats=torch.tensor(pts[idx])),
                    "t": torch.tensor(10)})
batch = sparse_collate_fn(samples)
model = SPVUnet(voxel_size=0.1, in_channels=3, nfs=(32, 64, 128, 256), num_layers=1,
                attn_chans=8, attn_start=3).to(dev)
x, t = batch["input"].to(dev), batch["t"].to(dev)
start = time.time()
out = model((x, t))
out.pow(2).mean().backward()
torch.cuda.synchronize()
print(f"SPVUnet forward+backward OK: output {tuple(out.shape)} in {time.time() - start:.2f}s")

# The metrics used by SPVD's evaluation (1-NNA, COV, MMD with CD and EMD).
a = torch.rand(4, 2048, 3, device=dev)
b = torch.rand(4, 2048, 3, device=dev)
res = compute_all_metrics(a, b, batch_size=4)
print("Chamfer / EMD metrics OK:", {k: round(float(v), 4) for k, v in res.items()})

print("environment OK")
