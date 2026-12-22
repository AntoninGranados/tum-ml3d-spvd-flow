"""Snap points onto sharp edges and corners, in the style of Dual Contouring.

For each voxel, the normals of the points around it are clustered. One cluster is
a flat region and is left alone. Two or three clusters give tangent planes whose
QEF is solved with a truncated SVD. Points of the voxel close to the resulting
edge line are projected onto it, and the point closest to a corner moves there.
The solution is constrained to the voxel: a line is clipped to the voxel, and a
line or corner outside it is ignored (the neighbouring voxel handles it).
"""
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree


def cluster_normals(normals, angle_deg=30.0, min_size=3, max_clusters=3):
    """Greedy clustering of unsigned normals. Returns (axes, labels); label -1 = unassigned."""
    cos = np.cos(np.radians(angle_deg))
    close = np.abs(normals @ normals.T) > cos
    labels = np.full(len(normals), -1)
    axes = []
    while len(axes) < max_clusters:
        free = labels < 0
        counts = (close & free).sum(1) * free
        seed = counts.argmax()
        if counts[seed] < min_size:
            break
        members = close[seed] & free
        axis = np.linalg.eigh(normals[members].T @ normals[members])[1][:, -1]
        labels[members] = len(axes)
        axes.append(axis)
    return np.array(axes).reshape(-1, 3), labels


def solve_qef(normals, points, rel_tol=0.1):
    """Minimise sum (n_i . (x - p_i))^2, staying at the mass point along weak directions."""
    mass = points.mean(0)
    u, s, vt = np.linalg.svd(normals, full_matrices=False)
    inv = np.where(s > rel_tol * s[0], 1 / np.maximum(s, 1e-12), 0)
    b = (normals * (points - mass)).sum(1)
    return mass + vt.T @ (inv * (u.T @ b))


def clip_line(x, d, lo, hi):
    """Parameters (t0, t1) of the part of x + t d inside the box, or None."""
    t0, t1 = -np.inf, np.inf
    for i in range(3):
        if abs(d[i]) < 1e-9:
            if not lo[i] <= x[i] <= hi[i]:
                return None
            continue
        a, b = sorted(((lo[i] - x[i]) / d[i], (hi[i] - x[i]) / d[i]))
        t0, t1 = max(t0, a), min(t1, b)
    return (t0, t1) if t0 <= t1 else None


def snap_edges(points, normals, voxel=0.3, radius=0.1, angle_deg=30.0, support=1.0,
               max_unassigned=0.35, max_residual=0.1):
    """Returns (snapped points, mask of moved points). Point order is kept.

    voxel         voxel size, in the units of `points`
    radius        only points closer than this to the edge / corner are moved
    angle_deg     normals within this angle share a cluster
    support       points within support * voxel of the voxel centre define the planes
    max_unassigned  skip the voxel if a larger share of its normals fits no cluster
    max_residual  skip the voxel if a plane fits its points worse than this (RMS,
                  in voxels); rejects thin parts with two parallel surfaces
    """
    points = np.asarray(points, np.float64)
    normals = np.asarray(normals, np.float64)
    out, moved = points.copy(), np.zeros(len(points), bool)
    tree = cKDTree(points)
    cells, inverse = np.unique(np.floor(points / voxel).astype(int), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    for c, cell in enumerate(cells):
        lo, hi = cell * voxel, (cell + 1) * voxel
        near = np.array(tree.query_ball_point((lo + hi) / 2, support * voxel), int)
        if len(near) < 6:
            continue
        axes, labels = cluster_normals(normals[near], angle_deg)
        if len(axes) < 2 or (labels < 0).mean() > max_unassigned:
            continue
        p = [points[near[labels == i]] for i in range(len(axes))]
        if any(np.sqrt((((q - q.mean(0)) @ a) ** 2).mean()) > max_residual * voxel
               for q, a in zip(p, axes)):
            continue

        def qef(ids):
            return solve_qef(np.concatenate([np.repeat(axes[i][None], len(p[i]), 0) for i in ids]),
                             np.concatenate([p[i] for i in ids]))

        own = np.flatnonzero(inverse == c)
        best, target = np.full(len(own), radius), points[own].copy()
        for i, j in combinations(range(len(axes)), 2):
            d = np.cross(axes[i], axes[j])
            d /= np.linalg.norm(d)
            x = qef((i, j))
            span = clip_line(x, d, lo, hi)
            if span is None:
                continue
            proj = x + np.clip((points[own] - x) @ d, *span)[:, None] * d
            dist = np.linalg.norm(points[own] - proj, axis=1)
            better = dist < best
            best[better], target[better] = dist[better], proj[better]
        if len(axes) == 3:
            x = qef((0, 1, 2))
            dist = np.linalg.norm(points[own] - x, axis=1)
            if (x >= lo).all() and (x <= hi).all() and dist.min() < radius:
                target[dist.argmin()] = x
                best[dist.argmin()] = 0
        hit = best < radius
        out[own[hit]], moved[own[hit]] = target[hit], True
    return out.astype(np.float32), moved
