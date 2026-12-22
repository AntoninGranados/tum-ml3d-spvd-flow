"""QEF snapping of saved clouds.

    python scripts/snap_edges.py IN.npz OUT.npz [--voxel 0.3 --radius 0.1 --angle 30]

IN holds `points` (B, N, 3) and optionally `normals`; without them PCA normals are
used. A .npy file with the points only works too.
"""
import argparse

import numpy as np

from edges.normals import pca_normals
from edges.snap import snap_edges

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--voxel", type=float, default=0.3)
    ap.add_argument("--radius", type=float, default=0.1)
    ap.add_argument("--angle", type=float, default=30.0)
    ap.add_argument("--k", type=int, default=16)
    args = ap.parse_args()
    data = np.load(args.input)
    data = {"points": data} if isinstance(data, np.ndarray) else dict(data)
    normals = data.get("normals")
    if normals is None:
        normals = np.stack([pca_normals(p, args.k) for p in data["points"]])
    res = [snap_edges(p, n, args.voxel, args.radius, args.angle) for p, n in zip(data["points"], normals)]
    moved = np.stack([r[1] for r in res])
    np.savez(args.output, points=np.stack([r[0] for r in res]), normals=normals, moved=moved)
    print(f"{moved.mean():.1%} of points snapped, wrote {args.output}")
