"""Scores models that should put more points on edges, against two sets of real clouds.

    python scripts/compare_density.py --model official=CKPT --model edge50=CKPT \
        --categories airplane --data-dir DATA --normals-dir CACHE --out RESULTS.json

References, the same for every call:
  uniform   2,048 uniform points of each validation shape, as in SPVD's evaluation
  edges     2,048 points of which exactly --edge-share are edge points

gen    unconditional samples: CD / EMD 1-NNA, coverage and MMD against both references, and
       spread (std of the log point spacing; the references give the values to aim for)
recon  validation shapes noised to --recon-t and denoised, starting from uniform points or
       from the edge-heavy ones: edge_share (points whose nearest real point is an edge
       point), edge_recall and Chamfer distance to the 15k cloud
"""
import argparse
import json
import time
from functools import partial
from multiprocessing import Pool

import numpy as np
import torch
from metrics.evaluation_metrics import knn, lgan_mmd_cov

from compare_edges import distances
from edges.data import make_dataset
from edges.metrics import recon_scores
from edges.model import load_model
from edges.normals import sample_edge_weighted, spacing_spread
from edges.pipeline import add_noise, denoise, stage1, use_schedule


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, metavar="NAME=CHECKPOINT")
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--normals-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--edge-share", type=float, default=0.5)
    ap.add_argument("--edge-method", default="boundary")
    ap.add_argument("--normal-k", type=int, default=64)
    ap.add_argument("--n", type=int, default=0, help="validation shapes, 0 = all")
    ap.add_argument("--n-points", type=int, default=2048)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--schedule", default="linear", choices=["linear", "warm0.1"],
                    help="noise schedule of all models (warm0.1 for airplanes)")
    ap.add_argument("--recon-t", type=int, default=100)
    ap.add_argument("--steps", type=int, default=100, help="DDIM steps")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_schedule(args.schedule)
    start = time.time()
    pool = Pool(args.workers)      # before the GPU is used, so no worker inherits its state

    data = dict(k=args.normal_k, workers=args.workers, method=args.edge_method)
    train = make_dataset(args.data_dir, args.categories, "train", args.normals_dir, **data)
    val = make_dataset(args.data_dir, args.categories, "val", args.normals_dir, stats=train, **data)
    del train
    n = min(args.n or len(val), len(val))
    mean, std = val.all_points_mean.reshape(1, 1, 3), val.all_points_std.item()
    results = {"args": vars(args), "n": n, "edge_share_of_15k": float(val.edges[:n].mean()),
               "recon": {}, "gen": []}

    def save(what):
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        print(f"[{(time.time() - start) / 60:.0f} min] {what}", flush=True)

    def tensor(a):                 # ShapeNet units for CD and EMD, as in SPVD
        return torch.tensor(a * std + mean, dtype=torch.float, device=device)

    def spread(clouds):
        return float(np.mean(pool.map(spacing_spread, list(clouds))))

    chunks = np.array_split(np.arange(n), -(-n // args.batch_size))      # no small last batch
    rng = np.random.default_rng(0)
    clouds = {key: np.stack([val.all_points[i][sample_edge_weighted(val.edges[i], args.n_points, share, rng, exact=True)]
                             for i in range(n)])
              for key, share in (("uniform", 0.0), ("edges", args.edge_share))}
    refs, within = {}, {}
    for key, c in clouds.items():
        results[f"ref_{key}_spread"] = spread(c)
        refs[key] = tensor(c)
        within[key] = distances(refs[key], refs[key], symmetric=True)
        save(f"reference {key}: spread {results[f'ref_{key}_spread']:.3f}")

    models = dict(m.split("=", 1) for m in args.model)
    for name, path in models.items():
        model, cfg = load_model(path, "M")
        if cfg.get("schedule", args.schedule if "categories" not in cfg else "linear") != args.schedule:
            raise SystemExit(f"{name} was not trained with the {args.schedule} schedule")
        model = model.to(device).eval()
        for key, c in clouds.items():
            torch.manual_seed(0)
            out = np.concatenate([denoise(model, add_noise(torch.tensor(c[ids], dtype=torch.float, device=device),
                                                           args.recon_t - 1), args.recon_t, steps=0).cpu().numpy()
                                  for ids in chunks])
            rows = pool.map(partial(recon_scores, eps=args.eps),
                            [(out[i], val.all_points[i], val.edges[i]) for i in range(n)])
            r = {k: [float(np.nanmean([q[k] for q in rows])), float(np.nanstd([q[k] for q in rows]) / n ** 0.5)]
                 for k in ("cd", "edge_recall", "edge_share", "flat_hole_p99")}
            results["recon"][f"{name}_from_{key}"] = r
            save(f"recon {name} from {key}: " + ", ".join(f"{k} {v[0]:.4f}" for k, v in r.items()))
        for seed in range(args.seeds):
            torch.manual_seed(100 + seed)
            x = np.concatenate([stage1(model, len(ids), args.n_points, args.steps, device).cpu().numpy()
                                for ids in chunks])
            row = {"model": name, "seed": seed, "spread": spread(x)}
            if seed == 0:          # a few samples to look at
                np.savez_compressed(f"{args.out[:-5]}_{name}_samples.npz", samples=x[:16].astype(np.float32),
                                    **{k: c[:16].astype(np.float32) for k, c in clouds.items()})
            x = tensor(x)
            own = distances(x, x, symmetric=True)
            for key in refs:
                cross = distances(refs[key], x)
                for d, metric in enumerate(("CD", "EMD")):
                    row[f"{key}_1nna_{metric}"] = float(knn(within[key][d], cross[d], own[d], 1)["acc"])
                    r = lgan_mmd_cov(cross[d].t())
                    row[f"{key}_cov_{metric}"], row[f"{key}_mmd_{metric}"] = float(r["lgan_cov"]), float(r["lgan_mmd"])
            results["gen"].append(row)
            save("gen " + json.dumps(row))
    pool.close()
    print("comparison done", flush=True)


if __name__ == "__main__":
    main()
