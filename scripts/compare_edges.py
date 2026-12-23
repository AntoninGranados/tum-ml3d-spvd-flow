"""Final comparison: is a trained stage 2 better than simply having more points?

    python scripts/compare_edges.py --official CKPT --edge-data CKPT --cascade CKPT \
        --data-dir DATA --normals-dir CACHE --out RESULTS.json

Methods (2,048 points unless noted):
  official        SPVD-M
  edge_data       run (b) at edge fraction 0
  cascade         official + stage 2, gamma 1 (8,192 points)
  cascade_gamma0  the same without edge focus in the allocation
  official_8k     control: SPVD-M sampling 8,192 points directly
  jitter_8k       control: official + 3 copies of each point moved by Gaussian noise

recon  validation shapes noised to --recon-t and denoised, compared with the clean cloud.
       edge_share: predicted points whose nearest clean point is an edge point.
       official_8k starts from 8,192 noised points of the shape, the others from 2,048.
gen    unconditional samples: CD / EMD 1-NNA, coverage, MMD on 2,048 points per cloud.
       flagged_share: points flagged as edges on those 2,048 points, with real clouds
       (ref_uniform, ref_edge_weighted) as the yardstick.
The main methods get every seed, the controls the first one. RESULTS.json is rewritten
after every step.
"""
import argparse
import json
import time
from functools import partial
from multiprocessing import Pool

import numpy as np
import torch
from metrics.evaluation_metrics import EMD, cham3D, knn, lgan_mmd_cov

from edges.data import make_dataset
from edges.metrics import flagged_share, recon_scores
from edges.model import load_model
from edges.normals import sample_edge_weighted
from edges.pipeline import add_noise, denoise, stage2

MAIN = ["official", "edge_data", "cascade"]
CONTROLS = ["cascade_gamma0", "jitter_8k", "official_8k"]


def jitter(x, std):
    extra = x.repeat(1, 3, 1)
    return torch.cat([x, extra + std * torch.randn_like(extra)], 1)


def split_on_oom(fn, x):
    """fn(x), in halves if the GPU runs out of memory. 8,192 points of pure noise fill so
    many voxels that SPVD's attention only fits for one or two clouds at a time."""
    try:
        return fn(x)
    except torch.cuda.OutOfMemoryError:
        if len(x) == 1:
            raise
    torch.cuda.empty_cache()       # outside the except block, which keeps the tensors alive
    half = len(x) // 2
    return torch.cat([split_on_oom(fn, x[:half]), split_on_oom(fn, x[half:])])


def expand(name, x, models, args):
    """From the 2,048-point cloud of the base model to the output of the method."""
    if name.startswith("cascade"):
        return stage2(models["cascade"], x, budget=3 * x.shape[1], gamma=0.0 if name.endswith("0") else 1.0)
    return jitter(x, args.jitter) if name == "jitter_8k" else x


def base_of(name):
    return "edge_data" if name == "edge_data" else "official_8k" if name == "official_8k" else "official"


@torch.no_grad()
def distances(a, b, symmetric=False, batch=64):
    """CD and EMD between all clouds of a and b. symmetric: b is a, compute half of it."""
    cd, emd = torch.zeros(len(a), len(b)), torch.zeros(len(a), len(b))
    for i in range(len(a)):
        for j in range(i if symmetric else 0, len(b), batch):
            y = b[j:j + batch].contiguous()
            x = a[i:i + 1].expand(len(y), -1, -1).contiguous()
            dl, dr = cham3D(x, y)
            cd[i, j:j + batch] = (dl.mean(1) + dr.mean(1)).cpu()
            emd[i, j:j + batch] = EMD(x, y, transpose=False).cpu()
    if symmetric:
        cd, emd = (torch.triu(m) + torch.triu(m, 1).T for m in (cd, emd))
    return cd, emd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official", required=True)
    ap.add_argument("--edge-data", required=True)
    ap.add_argument("--cascade", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--normals-dir", required=True)
    ap.add_argument("--categories", nargs="+", default=["chair"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-gen", type=int, default=0, help="0 = the whole validation split")
    ap.add_argument("--n-recon", type=int, default=256)
    ap.add_argument("--n-points", type=int, default=2048)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--recon-t", type=int, default=100)
    ap.add_argument("--steps", type=int, default=100, help="DDIM steps of the base models")
    ap.add_argument("--jitter", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.time()
    pool = Pool(args.workers)      # before the GPU is used, so no worker inherits its state

    data = dict(workers=args.workers)
    train = make_dataset(args.data_dir, args.categories, "train", args.normals_dir, **data)
    val = make_dataset(args.data_dir, args.categories, "val", args.normals_dir, stats=train, **data)
    del train
    models = {k: load_model(getattr(args, k), "M")[0].to(device).eval() for k in ("official", "edge_data", "cascade")}
    models["official_8k"] = models["official"]
    models["edge_data"].edge_fraction = 0.0
    results = {"args": vars(args), "recon": {}, "gen": []}

    def save(what):
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        print(f"[{(time.time() - start) / 60:.0f} min] {what}", flush=True)

    def chunks(n, size=args.batch_size):
        return [np.arange(i, min(i + size, n)) for i in range(0, n, size)]

    def make(name, base_clouds):
        return np.concatenate([expand(name, x, models, args).cpu().numpy() for x in base_clouds])

    n = min(args.n_recon, len(val))
    base = {}
    for name in MAIN + CONTROLS:
        b = base_of(name)
        if b not in base:
            torch.manual_seed(0)
            rng = np.random.default_rng(0)
            m = args.n_points * (4 if b == "official_8k" else 1)
            base[b] = []
            for ids in chunks(n):
                x = np.stack([val.all_points[i][rng.choice(15000, m, replace=False)] for i in ids])
                x = add_noise(torch.tensor(x, dtype=torch.float, device=device), args.recon_t - 1)
                base[b].append(split_on_oom(lambda x: denoise(models[b], x, args.recon_t, steps=0), x))
        clouds = make(name, base[b])
        rows = pool.map(partial(recon_scores, eps=args.eps),
                        [(clouds[i], val.all_points[i], val.edges[i]) for i in range(n)])
        results["recon"][name] = {k: [float(np.nanmean([r[k] for r in rows])),
                                      float(np.nanstd([r[k] for r in rows]) / n ** 0.5)] for k in rows[0]}
        save(f"recon {name}: " + ", ".join(f"{k} {v[0]:.4f}" for k, v in results["recon"][name].items()))
    results["recon_real_edge_share"] = float(val.edges[:n].mean())

    n = min(args.n_gen or len(val), len(val))
    rng = np.random.default_rng(1)
    mean, std = val.all_points_mean.reshape(1, 1, 3), val.all_points_std.item()

    def tensor(a):
        return torch.tensor(a * std + mean, dtype=torch.float, device=device)

    refs, within = {}, {}
    for key, f in (("uniform", 0.0), ("edge_weighted", 0.4)):
        ref = np.stack([val.all_points[i][sample_edge_weighted(val.edges[i], args.n_points, f, rng)] for i in range(n)])
        results[f"ref_{key}_flagged_share"] = float(np.mean(pool.map(flagged_share, list(ref))))
        refs[key] = tensor(ref)
        within[key] = distances(refs[key], refs[key], symmetric=True)
        save(f"reference {key}")

    for seed in range(args.seeds):
        base = {}
        for name in MAIN + (CONTROLS if seed == 0 else []):
            b = base_of(name)
            if b not in base:
                torch.manual_seed(100 + seed)
                m = args.n_points * (4 if b == "official_8k" else 1)
                size = 2 if b == "official_8k" else args.batch_size
                base[b] = [split_on_oom(lambda x: denoise(models[b], x, 1000, args.steps),
                                        torch.randn(len(ids), m, 3, device=device).clamp(-3, 3))
                           for ids in chunks(n, size)]
            clouds = make(name, base[b])
            clouds = np.stack([c[rng.choice(len(c), args.n_points, replace=False)] for c in clouds])
            row = {"method": name, "seed": seed,
                   "flagged_share": float(np.mean(pool.map(flagged_share, list(clouds))))}
            x = tensor(clouds)
            own = distances(x, x, symmetric=True)
            # The edge-weighted reference only with the first seed.
            for key in list(refs) if seed == 0 else ["uniform"]:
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
