"""Sampler check and evaluation of the low-noise sharpening stage, always with 2,048 points.

    python scripts/compare_sharpen.py --phase sampler --official CKPT --start CKPT ...
    python scripts/compare_sharpen.py --phase sharpen --start CKPT --model sharp07=CKPT ...

sampler  official model with DDIM and with DDPM (every timestep), from the same initial noise
         per seed; and the starting clouds: --start (edge-heavy model) with DDPM
sharpen  the starting clouds noised to --t0 and denoised by each --model, against the same
         clouds unsharpened. recon: the same on validation shapes that --start rebuilt from
         noise step --recon-t, where edge recall and holes can be measured; real_noisy starts
         from real points with --test-noise, which separates the model from its input

blur   noise std of real clouds that look equally thick (edges.metrics.blur_measure)
wing   thickness of the outer wings, to notice a wing that collapsed to one sheet
Both phases write to OUT/results.json and OUT/clouds. What is already there is not redone.
"""
import argparse
import json
import os
import time
from functools import partial
from multiprocessing import Pool

import numpy as np
import torch
from metrics.evaluation_metrics import knn, lgan_mmd_cov

from compare_edges import distances
from edges.data import make_dataset
from edges.metrics import recon_scores, shape_stats
from edges.model import load_model
from edges.normals import sample_edge_weighted
from edges.pipeline import add_noise, denoise, run, sharpen, use_schedule

LEVELS = [0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1]
NNA = [f"{r}_1nna_{m}" for r in ("uniform", "edges") for m in ("CD", "EMD")]


def mean_se(rows):
    """{key: [mean, standard error]} over clouds."""
    return {k: [float(np.nanmean([r[k] for r in rows])), float(np.nanstd([r[k] for r in rows]) / len(rows) ** 0.5)]
            for k in rows[0]}


def summarise(results, target=0.015):
    """Every sharpened set against its unsharpened start, over the seeds both have."""
    out = {}
    for name in sorted({k.split("|")[0] for k in results["gen"]} - {"official_ddim", "official_ddpm", "start"}):
        seeds = [k.split("|")[1] for k in results["gen"] if k.startswith(name + "|") and NNA[0] in results["gen"][k]]
        if not seeds:
            continue
        a, b = ([results["gen"][f"{m}|{s}"] for s in seeds] for m in ("start", name))
        change = {m: [y[m] - x[m] for x, y in zip(a, b)] for m in NNA}
        blur = float(np.mean([r["blur"] for r in b]))
        out[name] = {"blur": blur, "blur_start": float(np.mean([r["blur"] for r in a])), "1nna_change": change,
                     "sharp_enough": blur < target, "1nna_not_worse": all(np.mean(v) <= 0 for v in change.values())}
        out[name]["pass"] = out[name]["sharp_enough"] and out[name]["1nna_not_worse"]
    return out


def picture(path, columns, rows=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from edges.demo import draw
    fig = plt.figure(figsize=(4.2 * len(columns), 3.2 * rows))
    for j, (title, clouds) in enumerate(columns.items()):
        for i in range(min(rows, len(clouds))):
            ax = fig.add_subplot(rows, len(columns), i * len(columns) + j + 1, projection="3d")
            draw(ax, clouds[i], title=title if i == 0 else "", size=3)
    fig.subplots_adjust(0, 0, 1, 0.96, 0, 0)
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", required=True, choices=["sampler", "sharpen"])
    ap.add_argument("--official", help="needed by the sampler phase")
    ap.add_argument("--start", required=True, help="model of the starting clouds")
    ap.add_argument("--model", action="append", default=[], metavar="NAME=CHECKPOINT")
    ap.add_argument("--categories", nargs="+", default=["airplane"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--normals-dir", required=True)
    ap.add_argument("--out", required=True, help="folder")
    ap.add_argument("--schedule", default="warm0.1", choices=["linear", "warm0.1"])
    ap.add_argument("--edge-method", default="boundary")
    ap.add_argument("--normal-k", type=int, default=64)
    ap.add_argument("--edge-share", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=0, help="validation shapes, 0 = all")
    ap.add_argument("--n-points", type=int, default=2048)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ddim-steps", type=int, default=100)
    ap.add_argument("--ddpm-steps", type=int, default=0, help="0 = every timestep; other values only for tests")
    ap.add_argument("--t0", type=int, nargs="+", default=[20, 12],
                    help="start of the sharpening; 1-NNA only for the first")
    ap.add_argument("--recon-t", type=int, default=52)
    ap.add_argument("--test-noise", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_schedule(args.schedule)
    start = time.time()
    pool = Pool(args.workers)      # before the GPU is used, so no worker inherits its state
    os.makedirs(os.path.join(args.out, "clouds"), exist_ok=True)

    data = dict(k=args.normal_k, workers=args.workers, method=args.edge_method)
    train = make_dataset(args.data_dir, args.categories, "train", args.normals_dir, **data)
    val = make_dataset(args.data_dir, args.categories, "val", args.normals_dir, stats=train, **data)
    del train
    n = min(args.n or len(val), len(val))
    mean, std = val.all_points_mean.reshape(1, 1, 3), val.all_points_std.item()
    chunks = np.array_split(np.arange(n), -(-n // args.batch_size))      # no small last batch
    path = os.path.join(args.out, "results.json")
    results = {"n": n, "args": {}, "real": {}, "gen": {}, "recon": {}}
    if os.path.exists(path):
        with open(path) as f:
            results = json.load(f)
        if results["n"] != n:
            raise SystemExit(f"{path} is about {results['n']} shapes, not {n}")
    results["args"][args.phase] = vars(args)

    def save(what):
        with open(path + ".tmp", "w") as f:
            json.dump(results, f, indent=1)
        os.replace(path + ".tmp", path)
        print(f"[{(time.time() - start) / 60:.0f} min] {what}", flush=True)

    def load(name):
        model, cfg = load_model(name, "M")
        if "categories" in cfg and cfg.get("schedule", "linear") != args.schedule:
            raise SystemExit(f"{name} was not trained with the {args.schedule} schedule")
        model = model.to(device).eval()
        flat = torch.rand(2, 256, 3, device=device) * torch.tensor([2.0, 0.3, 2.0], device=device)
        with torch.no_grad():      # every cloud below 16 voxels: must not crash torchsparse
            assert torch.isfinite(run(model, flat, 0)["noise"]).all()
        return model

    def cached(name, make):
        file = os.path.join(args.out, "clouds", name + ".npy")
        if not os.path.exists(file):
            x = make().astype(np.float32)
            assert x.shape == (n, args.n_points, 3) and np.isfinite(x).all(), name
            np.save(file + ".tmp.npy", x)
            os.replace(file + ".tmp.npy", file)
        return np.load(file)

    def batched(fn, x):
        return np.concatenate([fn(torch.as_tensor(x[ids], dtype=torch.float, device=device)).cpu().numpy()
                               for ids in chunks])

    # Real clouds: references, calibration of the blur, ceilings.
    rng = np.random.default_rng(0)
    sel = {key: [sample_edge_weighted(val.edges[i], args.n_points, share, rng, exact=True) for i in range(n)]
           for key, share in (("uniform", 0.0), ("edges", args.edge_share))}
    real = {key: np.stack([val.all_points[i][s] for i, s in enumerate(ids)]) for key, ids in sel.items()}
    curves = {}
    for key, c in real.items():
        if key not in results["real"]:
            rows = [mean_se(pool.map(shape_stats, list(c + s * rng.standard_normal(c.shape)))) for s in LEVELS]
            rest = [np.setdiff1d(np.arange(len(val.all_points[i])), sel[key][i]) for i in range(n)]
            full = [(c[i], val.all_points[i], val.edges[i]) for i in range(n)]
            held = [(c[i], val.all_points[i][r], val.edges[i][r]) for i, r in enumerate(rest)]
            score = partial(recon_scores, eps=args.eps)
            results["real"][key] = {"levels": LEVELS, "by_level": rows, "ceiling": mean_se(pool.map(score, full)),
                                    "ceiling_other_points": mean_se(pool.map(score, held))}
            save(f"real {key}: thickness {[round(r['thickness'][0], 4) for r in rows]}, "
                 f"edge recall {results['real'][key]['ceiling']['edge_recall'][0]:.3f}")
        curves[key] = [r["thickness"][0] for r in results["real"][key]["by_level"]]
        if np.any(np.diff(curves[key]) <= 0):
            print(f"WARNING: the blur measure does not separate all levels ({key})")

    def stats(clouds):
        s = mean_se(pool.map(shape_stats, list(clouds)))
        s["blur"] = float(np.interp(s["thickness"][0], curves["edges"], LEVELS))
        s["blur_uniform_curve"] = float(np.interp(s["thickness"][0], curves["uniform"], LEVELS))
        return s

    refs, within = {}, {}

    def tensor(a):                 # ShapeNet units for CD and EMD, as in SPVD
        return torch.tensor(a * std + mean, dtype=torch.float, device=device)

    def score_gen(name, seed, clouds, nna=True):
        key = f"{name}|{seed}"
        if key not in results["gen"]:
            row = stats(clouds)
            if nna:
                for k, c in real.items():
                    if k not in refs:
                        refs[k] = tensor(c)
                        within[k] = distances(refs[k], refs[k], symmetric=True)
                x = tensor(clouds)
                own = distances(x, x, symmetric=True)
                for k in refs:
                    cross = distances(refs[k], x)
                    for d, metric in enumerate(("CD", "EMD")):
                        row[f"{k}_1nna_{metric}"] = float(knn(within[k][d], cross[d], own[d], 1)["acc"])
                        r = lgan_mmd_cov(cross[d].t())
                        row[f"{k}_cov_{metric}"], row[f"{k}_mmd_{metric}"] = float(r["lgan_cov"]), float(r["lgan_mmd"])
            results["gen"][key] = row
            save(f"gen {key}: " + json.dumps(row))
        return results["gen"][key]

    def score_recon(name, clouds, blur=None):
        if name not in results["recon"]:
            rows = pool.map(partial(recon_scores, eps=args.eps),
                            [(clouds[i], val.all_points[i], val.edges[i]) for i in range(n)])
            results["recon"][name] = {**mean_se(rows), **stats(clouds)}
            r = results["recon"][name]
            save(f"recon {name}: blur {r['blur']:.4f}, " + ", ".join(
                f"{k} {r[k][0]:.4f}" for k in ("cd", "edge_recall", "edge_share", "flat_hole_p99", "wing", "wing_middle")))
        return results["recon"][name]

    def generate(model, seed, steps):
        g = torch.Generator().manual_seed(1000 + seed)       # the same start for every model and sampler
        x = torch.randn(n, args.n_points, 3, generator=g).clamp(-3, 3).numpy()
        torch.manual_seed(100 + seed)
        return batched(lambda b: denoise(model, b, 1000, steps), x)

    if args.phase == "sampler":
        official, base = load(args.official), load(args.start)
        jobs = [("official_ddim", official, args.ddim_steps, s) for s in range(args.seeds)]
        jobs += [("official_ddpm", official, args.ddpm_steps, 0)]
        jobs += [("start", base, args.ddpm_steps, s) for s in range(args.seeds)]
        jobs += [("official_ddpm", official, args.ddpm_steps, s) for s in range(1, args.seeds)]
        for name, model, steps, seed in jobs:
            score_gen(name, seed, cached(f"{name}_s{seed}", lambda: generate(model, seed, steps)))
    else:
        base = load(args.start)
        models = {k: load(v) for k, v in (m.split("=", 1) for m in args.model)}

        def sharpened(model, x, t0, blur, seed):
            torch.manual_seed(200 + seed)
            return batched(lambda b: sharpen(model, b, t0, blur), x)

        # recon: shapes rebuilt by the starting model, and real points with known noise.
        torch.manual_seed(0)
        noisy = cached("recon_start", lambda: batched(
            lambda b: denoise(base, add_noise(b, args.recon_t - 1), args.recon_t, steps=0), real["edges"]))
        inputs = {"start": (noisy, score_recon("start", noisy)["blur"])}
        r = np.random.default_rng(1)
        test = real["edges"] + args.test_noise * r.standard_normal(real["edges"].shape)
        inputs["real_noisy"] = (test, args.test_noise)
        score_recon("real_noisy", test)
        for source, (x, blur) in inputs.items():
            for name, model in models.items():
                for t0 in args.t0:
                    key = f"{source}_{name}_t{t0}"
                    score_recon(key, cached("recon_" + key, lambda: sharpened(model, x, t0, blur, 0)))
        for seed in range(args.seeds):
            x = np.load(os.path.join(args.out, "clouds", f"start_s{seed}.npy"))
            blur = score_gen("start", seed, x)["blur"]
            for i, t0 in enumerate(args.t0):
                for name, model in models.items():
                    key = f"{name}_t{t0}"
                    score_gen(key, seed, cached(f"{key}_s{seed}", lambda: sharpened(model, x, t0, blur, seed)), nna=i == 0)
        results["summary"] = summarise(results)
        save("summary " + json.dumps(results["summary"]))
        saved, t0 = os.path.join(args.out, "clouds"), args.t0[0]
        picture(os.path.join(args.out, "recon.png"),
                {"real": real["edges"], "unsharpened": noisy,
                 **{k: np.load(f"{saved}/recon_start_{k}_t{t0}.npy") for k in models}})
        picture(os.path.join(args.out, "gen.png"),
                {"unsharpened": np.load(f"{saved}/start_s0.npy"),
                 **{k: np.load(f"{saved}/{k}_t{t0}_s0.npy") for k in models}})
    pool.close()
    print(f"{args.phase} done", flush=True)


if __name__ == "__main__":
    main()
