"""Helpers of notebooks/edges_summary.ipynb: example chairs, saved scores and figures.

With a GPU the chairs are generated and saved to notebooks/edges_data/clouds.npz;
without one that file is read, so the notebook also runs on a laptop.
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from edges.metrics import recon_scores
from edges.normals import (angular_error, edge_flags, normals_and_edges, pca_normals,
                           sample_edge_weighted)
from edges.snap import snap_edges

DATA = Path(__file__).resolve().parents[2] / "notebooks" / "edges_data"
GREY, RED, BLUE, GREEN = "#9aa5b1", "#d1495b", "#2e6f9e", "#3a7d44"
NAMES = {"official": "Official SPVD-M (2,048 points)", "edge_data": "(b) edge data (2,048)",
         "cascade": "(c) cascade (8,192)", "cascade_gamma0": "(c) without edge focus (8,192)",
         "jitter_8k": "Control: shifted copies (8,192)", "official_8k": "Control: official, 8,192 directly"}


# ---------------------------------------------------------------- example chairs
def make_clouds(n=8, n_gen=4, seed=0):
    """Runs the four trained models on a few validation chairs (needs a GPU)."""
    import torch
    from edges.data import make_dataset
    from edges.model import load_model
    from edges.pipeline import add_noise, denoise, predicted_normals, stage1, stage2
    if os.environ.get("GPU_SHARE"):     # leave room for another program on the same GPU
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_SHARE"]))
    ckpt, normals = Path(os.environ["CHECKPOINTS"]), os.environ["NORMALS_DIR"]
    paths = {"official": ckpt / "spvd_pretrained/Generation/SPVD_M/chair.pt",
             "a": ckpt / "edges/a_normals-chair/final.pt", "b": ckpt / "edges/b_edge_data-chair/final.pt",
             "c": ckpt / "edges/c_cascade-chair/final.pt"}
    m = {k: load_model(str(p), "M")[0].cuda().eval() for k, p in paths.items()}
    m["b"].edge_fraction = 0.0
    train = make_dataset(os.environ["DATA_DIR"], ["chair"], "train", normals, workers=2)
    val = make_dataset(os.environ["DATA_DIR"], ["chair"], "val", normals, stats=train, workers=2)
    rng = np.random.default_rng(seed)
    real = val.all_points[:n].astype(np.float32)
    start = np.stack([p[rng.choice(len(p), 2048, replace=False)] for p in real])
    out = {"real": real}

    def batches(fn, x, size=4):
        return torch.cat([fn(x[i:i + size]) for i in range(0, len(x), size)])

    def seeded(fn, x):                  # every model gets the same random numbers
        torch.manual_seed(seed)
        return batches(fn, x)

    with torch.no_grad():
        # Rebuild known chairs: add noise up to step 100 of 1,000, then denoise.
        torch.manual_seed(seed)
        noisy = add_noise(torch.tensor(start).cuda(), 99)
        for name, key in (("official", "official"), ("a", "a"), ("edge_data", "b")):
            out[name] = seeded(lambda x: denoise(m[key], x, 100, steps=0), noisy)
        out["a_normals"] = batches(lambda x: predicted_normals(m["a"], x), out["a"])
        base = out["official"]
        out["cascade"] = seeded(lambda x: stage2(m["c"], x, gamma=1.0, rng=np.random.default_rng(seed)), base)
        out["cascade_gamma0"] = seeded(lambda x: stage2(m["c"], x, gamma=0.0, rng=np.random.default_rng(seed)), base)
        extra = base.repeat(1, 3, 1)
        out["jitter_8k"] = torch.cat([base, extra + 0.05 * torch.randn_like(extra)], 1)
        # Completely new chairs, from pure noise.
        for name in ("official", "b"):
            torch.manual_seed(seed + 1)
            out[f"new_{name}"] = stage1(m[name], n_gen, 2048, 100, "cuda")
        out["new_cascade"] = seeded(lambda x: stage2(m["c"], x, rng=np.random.default_rng(seed)), out["new_official"])
    out = {k: v if isinstance(v, np.ndarray) else v.cpu().numpy().astype(np.float32) for k, v in out.items()}
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / "clouds.npz", **out)
    return out


def get_clouds():
    try:
        import torch
        live = torch.cuda.is_available() and "DATA_DIR" in os.environ
    except ImportError:
        live = False
    if live:
        clouds, how = make_clouds(), "generated now on the GPU"
    else:
        clouds, how = dict(np.load(DATA / "clouds.npz")), "read from the saved file (no GPU needed)"
    print(f"{len(clouds['real'])} real chairs and the model outputs: {how}")
    clouds["edges"] = np.stack([normals_and_edges(p)[1] for p in clouds["real"]])
    clouds["normals"] = np.stack([normals_and_edges(p)[0] for p in clouds["real"]])
    return clouds


def first_labels(points, k=16):
    """The first, wrong recipe: ordinary PCA normals, which blur across edges."""
    nn = cKDTree(points).query(points, k=k)[1]
    return edge_flags(pca_normals(points, nn=nn), nn)


def near_edge(clouds, name, i):
    """Points of a rebuilt chair whose closest real point is an edge point."""
    return clouds["edges"][i][cKDTree(clouds["real"][i]).query(clouds[name][i])[1]]


# ---------------------------------------------------------------- figures
def draw(ax, points, marked=None, title="", size=1.5, values=None, vmax=60):
    p = points[:, [0, 2, 1]]            # the y axis of ShapeNet points up
    kw = dict(s=size, linewidths=0, depthshade=False)
    if values is not None:
        ax.scatter(*p.T, c=values, cmap="viridis_r", vmin=0, vmax=vmax, **kw)
    else:
        marked = np.zeros(len(p), bool) if marked is None else marked
        ax.scatter(*p[~marked].T, c=GREY, alpha=0.55, **kw)
        ax.scatter(*p[marked].T, c=RED, **{**kw, "s": size * 1.8})
    mid, r = (p.max(0) + p.min(0)) / 2, (p.max(0) - p.min(0)).max() / 2 * 0.8
    for f, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid):
        f(c - r, c + r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(18, -58)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)


def chairs(panels, width=4.0, height=4.0):
    """panels: rows of dicts with the arguments of `draw`."""
    rows, cols = len(panels), len(panels[0])
    fig = plt.figure(figsize=(width * cols, height * rows))
    for i, p in enumerate(x for row in panels for x in row):
        draw(fig.add_subplot(rows, cols, i + 1, projection="3d"), **p)
    fig.subplots_adjust(0, 0, 1, 0.93, 0, 0.08)
    plt.show()


def bars(labels, values, title, errors=None, highlight=(), unit="%", figsize=(7.5, 2.8)):
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, xerr=errors, color=[BLUE if i in highlight else GREY for i in range(len(labels))], height=0.65)
    pad = max(values) * 0.02
    for yy, v, e in zip(y, values, errors if errors is not None else [0] * len(values)):
        ax.text(v + e + pad, yy, f"{v:.1f}{unit}", va="center", fontsize=9)
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(0, max(values) * 1.15)
    ax.set_title(title, fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.show()


def table(header, rows):
    from IPython.display import Markdown, display
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    display(Markdown("\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])))


# ---------------------------------------------------------------- live tests
def normal_errors(clouds):
    """Errors in degrees on the rebuilt chairs of (a): (estimated, predicted), per point."""
    out = {"estimated": [], "predicted": [], "edge": []}
    for i, p in enumerate(clouds["a"]):
        near = cKDTree(clouds["real"][i]).query(p)[1]
        true = clouds["normals"][i][near]
        out["estimated"].append(angular_error(pca_normals(p), true))
        out["predicted"].append(angular_error(clouds["a_normals"][i], true))
        out["edge"].append(clouds["edges"][i][near])
    return out


def live_scores(clouds, names):
    out = {}
    for name in names:
        rows = [recon_scores((p, clouds["real"][i], clouds["edges"][i]), 0.05) for i, p in enumerate(clouds[name])]
        out[name] = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    return out


def noisy_box(n=6000, half=(1.0, 0.8, 0.6), noise=0.01, seed=0):
    """Points on a box with exact normals, slightly noisy."""
    rng, half = np.random.default_rng(seed), np.asarray(half)
    area = half.prod() / half
    axis = rng.choice(3, n, p=area / area.sum())
    p, normal, sign = rng.uniform(-1, 1, (n, 3)) * half, np.zeros((n, 3)), rng.choice([-1, 1], n)
    p[np.arange(n), axis], normal[np.arange(n), axis] = sign * half[axis], sign
    return p + rng.normal(0, noise, p.shape), normal, half


def box_edge_distance(p, half):
    gap = np.sort(np.abs(half - np.abs(p)), 1)
    return np.hypot(gap[:, 0], gap[:, 1])


def density_test(clouds, n_chairs=4, noise=0.03):
    """Edge recall of real chairs resampled with noise, before and after ideal snapping."""
    rows = {}
    for label, n, share in (("2,048 points", 2048, 0.0), ("8,192 points", 8192, 0.0),
                            ("8,192 points, 40% drawn from edges", 8192, 0.4)):
        r = []
        for i in range(n_chairs):
            rng = np.random.default_rng(i)
            real, edges = clouds["real"][i], clouds["edges"][i]
            sel = sample_edge_weighted(edges, n, share, rng)
            p = real[sel] + rng.normal(0, noise, (n, 3))
            snapped = snap_edges(p, clouds["normals"][i][sel])[0]
            r.append([recon_scores((q, real, edges), 0.05)["edge_recall"] for q in (p, snapped)])
        rows[label] = 100 * np.nanmean(r, 0)
    return rows


# ---------------------------------------------------------------- saved scores
def saved(name):
    with open(DATA / f"{name}.json") as f:
        return json.load(f)


def nna(name, variant="stage1"):
    """1-NNA (CD, EMD) in % on 128 chairs, from the evaluation after training."""
    g = saved(name)["results"][variant]["gen_uniform"]
    return [100 * next(v for k, v in g.items() if "1-NN" in k and m in k and "acc" in k and "acc_" not in k)
            for m in ("CD", "EMD")]


def final_generation():
    """Rows of the final comparison that are finished: name, draws, 1-NNA CD, 1-NNA EMD, edge share."""
    r = saved("comparison")
    rows = []
    for name in NAMES:
        g = [x for x in r["gen"] if x["method"] == name]
        if g:
            def ms(key):
                v = [100 * x[key] for x in g]
                return f"{np.mean(v):.1f}" + (f" ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else "")
            rows.append([NAMES[name], len(g), ms("uniform_1nna_CD"), ms("uniform_1nna_EMD"), ms("flagged_share")])
    return rows, len(r["gen"]), 100 * r["ref_uniform_flagged_share"]
