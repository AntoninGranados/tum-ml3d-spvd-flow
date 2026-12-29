"""Inference: stage 1 (SPVD) -> stage 2 (denser, edge-aware) -> QEF snapping.

All clouds are (B, N, 3) tensors in the normalised space of the training data.
"""
import numpy as np
import torch
from datasets.utils import NoiseSchedulerDDPM
from models.sparse_utils import batch_sparse_quantize_torch
from torchsparse import SparseTensor

from edges.data import SCHEDULES
from edges.normals import pca_normals, planar_normals
from edges.snap import snap_edges

VOXEL = 0.1    # voxel size of the backbones, unless the model says otherwise
ALPHA_HAT = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000), 0)


def use_schedule(name):
    """Noise schedule of everything below; it must be the one the model was trained with."""
    global ALPHA_HAT
    ALPHA_HAT = torch.as_tensor(NoiseSchedulerDDPM(n_steps=1000, **SCHEDULES[name]).ᾱ)


def to_sparse(x):
    """SparseTensor of a (B, N, C) tensor, and the flat index of the point behind each row."""
    xyz = x[..., :3] - x[..., :3].min(1, keepdim=True).values
    coords, idx = batch_sparse_quantize_torch(xyz, voxel_size=1e-5, return_index=True, return_batch_index=False)
    return SparseTensor(coords=coords.int(), feats=x.reshape(-1, x.shape[-1])[idx]), idx


def run(model, x, t):
    """model.predict at timestep t, with the per-point outputs back in the order of x."""
    # torchsparse keeps no voxel if the largest cloud of the batch spans fewer than 16 voxels
    # along an axis: the backbone halves the grid four times. Flat airplanes do. It fails with
    # a delayed CUDA error, so this is checked first: a copy of the first cloud, stretched to
    # 20 voxels, makes the batch tall enough, and its own output is dropped.
    size = x[..., :3].amax(1) - x[..., :3].amin(1)
    voxel = getattr(model, "voxel_size", VOXEL)
    flat = bool((size.amax(0) < 16 * voxel).any())
    inp = x
    if flat:
        extra = x[:1].clone()
        extra[..., :3] *= (20 * voxel / size[0].clamp(min=1e-3)).clamp(min=1)
        inp = torch.cat([x, extra])
    sp, idx = to_sparse(inp)
    out = model.predict((sp, torch.full((len(inp),), t, device=x.device, dtype=torch.long)))
    if flat:
        keep = idx < x.shape[0] * x.shape[1]
        idx = idx[keep]
        out = {k: v[keep] if k in ("noise", "normal") else v for k, v in out.items()}
        if "voxel" in out:
            keep = out["voxel"][:, 0] < len(x)
            out["voxel"], out["edge_logit"] = out["voxel"][keep], out["edge_logit"][keep]
    for k in ("noise", "normal"):
        if k in out:
            full = out[k].new_zeros(x.shape[0] * x.shape[1], 3)
            full[idx] = out[k]
            out[k] = full.reshape(*x.shape[:2], 3)
    return out


def add_noise(x0, t):
    ab = ALPHA_HAT[t].item()
    return ab ** 0.5 * x0 + (1 - ab) ** 0.5 * torch.randn_like(x0)


@torch.no_grad()
def denoise(model, x, t0=1000, steps=100, fixed=None):
    """Reverse process from timestep t0 - 1 to a clean cloud.

    steps  DDIM steps; 0 means DDPM with every timestep, as in the paper
    fixed  clean conditioning points (B, M, 3), put in front of x and never moved
    """
    device = x.device
    ts = (list(range(t0 - 1, -1, -1)) if steps == 0
          else torch.linspace(0, t0 - 1, min(steps, t0)).round().long().flip(0).tolist())
    for i, t in enumerate(ts):
        inp = x
        if fixed is not None:
            inp = torch.cat([torch.cat([fixed, torch.ones_like(fixed[..., :1])], -1),
                             torch.cat([x, torch.zeros_like(x[..., :1])], -1)], 1)
        noise = run(model, inp, t)["noise"][:, -x.shape[1]:]
        ab = ALPHA_HAT[t].item()
        if steps == 0:
            beta = 1 - ab / (ALPHA_HAT[t - 1].item() if t else 1.0)
            x = (x - beta / (1 - ab) ** 0.5 * noise) / (1 - beta) ** 0.5
            if t:
                x = x + beta ** 0.5 * torch.randn(x.shape, device=device)
        else:
            prev = ALPHA_HAT[ts[i + 1]].item() if i + 1 < len(ts) else 1.0
            x = prev ** 0.5 * (x - (1 - ab) ** 0.5 * noise) / ab ** 0.5 + (1 - prev) ** 0.5 * noise
    return x


def sharpen(model, x, t0, blur=0.0):
    """Noises whole clouds to the level of timestep t0 - 1 and denoises them; every point moves.

    blur  noise std the clouds already have (see metrics.blur_measure). It counts towards the
          noise of that timestep, so the model sees the total amount it was trained on.
    """
    ab = ALPHA_HAT[t0 - 1].item()
    extra = max(1 - ab - ab * blur ** 2, 0.0) ** 0.5
    return denoise(model, ab ** 0.5 * x + extra * torch.randn_like(x), t0, steps=0)


def stage1(model, n, n_points=2048, steps=100, device="cuda"):
    return denoise(model, torch.randn(n, n_points, 3, device=device).clamp(-3, 3), 1000, steps)


def allocate(score, budget, gamma=1.0, floor=0.1):
    """Points per voxel: proportional to max(score^gamma, floor), summing to budget."""
    w = np.maximum(np.asarray(score, np.float64) ** gamma, floor)
    share = w / w.sum() * budget
    n = np.floor(share).astype(int)
    n[np.argsort(n - share, kind="stable")[:budget - n.sum()]] += 1
    return n


@torch.no_grad()
def stage2(model, coarse, budget=6144, gamma=1.0, floor=0.1, t0=60, steps=0, seed_std=0.025, rng=None):
    """Adds `budget` points per cloud, more of them in voxels that look like edges.

    Edge-ness comes from a pass on the coarse cloud alone at t = 0. The new points
    start at coarse points of their voxel, spread by `seed_std` and noised to t0 (a
    truncated start as in SDEdit), so they stay near the voxel they were assigned to.
    """
    rng = rng or np.random.default_rng()
    marked = torch.cat([coarse, torch.ones_like(coarse[..., :1])], -1)
    out = run(model, marked, 0)
    voxel, score = out["voxel"].cpu().numpy(), out["edge_logit"].sigmoid().cpu().numpy()
    cell = torch.floor((coarse - coarse.min(1, keepdim=True).values) / VOXEL).long().cpu().numpy()
    seeds = np.empty((len(coarse), budget), int)
    for b in range(len(coarse)):
        here = voxel[:, 0] == b
        row = {tuple(v): i for i, v in enumerate(voxel[here][:, 1:])}
        # Voxel of each coarse point (-1 only for float rounding at a voxel border).
        which = np.array([row.get(tuple(c), -1) for c in cell[b]])
        used = np.unique(which[which >= 0])
        counts = allocate(score[here][used], budget, gamma, floor)
        seeds[b] = np.concatenate([rng.choice(np.flatnonzero(which == v), c) for v, c in zip(used, counts)])
    x = torch.gather(coarse, 1, torch.as_tensor(seeds, device=coarse.device)[..., None].expand(-1, -1, 3))
    x = add_noise(x + seed_std * torch.randn_like(x), t0 - 1)
    return torch.cat([coarse, denoise(model, x, t0, steps, fixed=coarse)], 1)


@torch.no_grad()
def predicted_normals(model, x, n_coarse=0):
    """Normals of a clean cloud, from the normal head at t = 0. n_coarse: see stage 2."""
    if n_coarse:
        mask = (torch.arange(x.shape[1], device=x.device) < n_coarse).float()[None, :, None]
        x = torch.cat([x, mask.expand(len(x), -1, 1)], -1)
    return run(model, x, 0)["normal"]


def finish(x, variant, model=None, n_coarse=0, k=16):
    """Normals and optional snapping. Returns numpy (points, normals, share of moved points)."""
    pts = x.cpu().numpy()
    kind = variant.get("normals", "pca")
    if kind == "predicted":
        if model is None or model.normal_head is None:
            raise ValueError("variant asks for predicted normals but the model has no normal head")
        normals = predicted_normals(model, x, n_coarse).cpu().numpy()
    elif kind == "planar":
        normals = np.stack([planar_normals(p, k)[0] for p in pts])
    else:
        normals = np.stack([pca_normals(p, k) for p in pts])
    if not variant.get("snap", False):
        return pts, normals, 0.0
    res = [snap_edges(p, n, variant.get("snap_voxel", 0.3), variant.get("snap_radius", 0.1),
                      variant.get("snap_angle", 30.0)) for p, n in zip(pts, normals)]
    return np.stack([r[0] for r in res]), normals, float(np.mean([r[1].mean() for r in res]))


def refine(x, variant, stage1_model, stage2_model=None):
    """Everything after stage 1, for one variant (see configs/edges/ablation.json)."""
    if not variant.get("stage2", False):
        return finish(x, variant, stage1_model)
    if stage2_model is None:
        raise ValueError(f"variant {variant.get('name')} needs a stage-2 checkpoint")
    dense = stage2(stage2_model, x, variant.get("budget", 6144), variant.get("gamma", 1.0),
                   variant.get("floor", 0.1), variant.get("t0", 60))
    return finish(dense, variant, stage2_model, n_coarse=x.shape[1])
