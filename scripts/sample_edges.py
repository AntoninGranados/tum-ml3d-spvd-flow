"""Generates point clouds: stage 1 -> (stage 2) -> (QEF snapping).

    python scripts/sample_edges.py --stage1 CKPT [--stage2 CKPT] --out clouds.npz \
        --variant '{"stage2": true, "gamma": 1.0, "snap": true, "normals": "predicted"}'

--stage1 is a checkpoint of train_edges.py or an official SPVD one (give its --size).
The variant keys are those of configs/edges/ablation.json. The clouds are in the
normalised space of the training data.
"""
import argparse
import json

import numpy as np
import torch

from edges.model import load_model
from edges.pipeline import refine, stage1

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2")
    ap.add_argument("--size", default="M", help="size of an official SPVD checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--n-points", type=int, default=2048, help="points of the stage-1 cloud")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=100, help="DDIM steps of stage 1; 0 = DDPM")
    ap.add_argument("--edge-fraction", type=float, default=0.0, help="condition of a --fraction-cond model")
    ap.add_argument("--variant", type=json.loads, default={}, help="JSON object")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m1 = load_model(args.stage1, args.size)[0].to(device).eval()
    m2 = load_model(args.stage2)[0].to(device).eval() if args.stage2 else None
    m1.edge_fraction = args.edge_fraction
    points, normals = [], []
    for i in range(0, args.n, args.batch_size):
        x = stage1(m1, min(args.batch_size, args.n - i), args.n_points, args.steps, device)
        p, nrm, moved = refine(x, args.variant, m1, m2)
        points.append(p)
        normals.append(nrm)
        print(f"{i + len(p)}/{args.n} clouds, {moved:.1%} of points snapped", flush=True)
    np.savez(args.out, points=np.concatenate(points), normals=np.concatenate(normals))
    print("wrote", args.out)
