"""Scores the variants of an ablation file (configs/edges/ablation.json).

Two experiments on the validation split:

recon  Every variant refines a cloud of a known shape: a uniform sample of a validation
       shape, noised to --recon-t and denoised by stage 1. Paired with the clean 15k
       cloud: Chamfer, edge Chamfer, edge recall, flat-region holes, normal errors.
gen    Unconditional samples. CD / EMD 1-NNA, coverage and MMD against uniform and
       edge-weighted reference sets (SPVD's metrics; needs the CUDA extensions).

Distances are in normalised units for recon and in ShapeNet units for gen (as in SPVD).
The labels are normals and edge flags estimated from the clean 15k clouds, not mesh labels.
"""
import argparse
import json

import numpy as np
import torch
from scipy.spatial import cKDTree

from edges.data import make_dataset
from edges.metrics import edge_metrics
from edges.model import load_model
from edges.normals import EDGE_K, angular_error, edge_flags, sample_edge_weighted
from edges.pipeline import add_noise, denoise, refine, stage1


def score(points, normals, ref, ref_normals, ref_edges, reliable, eps):
    """Paired metrics of one cloud."""
    k = min(EDGE_K, len(points))
    out = edge_metrics(points, edge_flags(normals, cKDTree(points).query(points, k=k)[1]), ref, ref_edges, eps)
    nearest = cKDTree(ref).query(points)[1]
    err, near_edge = angular_error(normals, ref_normals[nearest].astype(np.float32)), ref_edges[nearest]
    out["angle"] = float(err[reliable[nearest]].mean())
    out["angle_edge"] = float(err[near_edge].mean()) if near_edge.any() else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2", help="without it, variants with stage 2 are skipped")
    ap.add_argument("--size", default="M", help="size of an official SPVD checkpoint")
    ap.add_argument("--variants", default="configs/edges/ablation.json")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--normals-dir", required=True)
    ap.add_argument("--categories", nargs="+", default=["chair"])
    ap.add_argument("--out", required=True, help="JSON file for the results")
    ap.add_argument("--n-recon", type=int, default=64)
    ap.add_argument("--n-gen", type=int, default=0, help="0 skips the gen experiment")
    ap.add_argument("--n-points", type=int, default=2048)
    ap.add_argument("--recon-t", type=int, default=100)
    ap.add_argument("--steps", type=int, default=100, help="DDIM steps of stage 1; 0 = DDPM")
    ap.add_argument("--edge-fraction", type=float, default=0.0, help="condition of a --fraction-cond model")
    ap.add_argument("--ref-edge-fraction", type=float, default=0.4)
    ap.add_argument("--eps", type=float, default=0.05, help="distance for edge recall")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m1 = load_model(args.stage1, args.size)[0].to(device).eval()
    m2 = load_model(args.stage2)[0].to(device).eval() if args.stage2 else None
    m1.edge_fraction = args.edge_fraction
    # The training split gives the normalisation.
    train = make_dataset(args.data_dir, args.categories, "train", args.normals_dir, workers=args.workers)
    val = make_dataset(args.data_dir, args.categories, "val", args.normals_dir, stats=train, workers=args.workers)
    with open(args.variants) as f:
        variants = json.load(f)

    usable = []
    for v in variants:
        head = m2 if v.get("stage2") else m1
        if v.get("stage2") and m2 is None:
            print("skipped (no stage-2 checkpoint):", v["name"])
        elif v.get("normals") == "predicted" and head.normal_head is None:
            print("skipped (no normal head):", v["name"])
        else:
            usable.append(v)
    results = {v["name"]: {"variant": v} for v in usable}

    def in_batches(n):
        return [np.arange(i, min(i + args.batch_size, n)) for i in range(0, n, args.batch_size)]

    n = min(args.n_recon, len(val))
    rows = {v["name"]: [] for v in usable}
    for ids in in_batches(n):
        x = np.stack([val.all_points[i][rng.choice(15000, args.n_points, replace=False)] for i in ids])
        x = denoise(m1, add_noise(torch.tensor(x, dtype=torch.float, device=device), args.recon_t - 1),
                    args.recon_t, steps=0)
        for v in usable:
            points, normals, moved = refine(x, v, m1, m2)
            for i, p, nrm in zip(ids, points, normals):
                rows[v["name"]].append({**score(p, nrm, val.all_points[i], val.normals[i], val.edges[i],
                                                val.reliable[i], args.eps),
                                        "moved": moved})
    for name, r in rows.items():
        if r:
            results[name]["recon"] = {k: float(np.nanmean([q[k] for q in r])) for k in r[0]}
            print(name, {k: round(x, 4) for k, x in results[name]["recon"].items()}, flush=True)

    if args.n_gen:
        from metrics.evaluation_metrics import compute_all_metrics
        n = min(args.n_gen, len(val))
        mean, std = val.all_points_mean.reshape(1, 1, 3), float(val.all_points_std)
        refs = {}
        for key, f in (("uniform", 0.0), ("edge_weighted", args.ref_edge_fraction)):
            sel = [sample_edge_weighted(val.edges[i], args.n_points, f, rng) for i in range(n)]
            refs[key] = np.stack([val.all_points[i][s] for i, s in enumerate(sel)])
        base = [stage1(m1, len(ids), args.n_points, args.steps, device) for ids in in_batches(n)]

        def tensor(a):
            return torch.tensor(a * std + mean, dtype=torch.float, device=device)

        for v in usable:
            clouds = np.concatenate([refine(x, v, m1, m2)[0] for x in base])
            # EMD needs equal sizes: denser clouds are subsampled uniformly.
            clouds = np.stack([c[rng.choice(len(c), args.n_points, replace=False)] for c in clouds])
            for key, ref in refs.items():
                m = compute_all_metrics(tensor(clouds), tensor(ref), batch_size=32)
                results[v["name"]][f"gen_{key}"] = {k: float(x) for k, x in m.items()}
            print(v["name"], {k: results[v["name"]][k] for k in ("gen_uniform", "gen_edge_weighted")}, flush=True)

    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
