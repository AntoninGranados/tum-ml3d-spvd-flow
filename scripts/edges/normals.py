"""Normals, edge labels and normal errors for point clouds (numpy / scipy, CPU).

PointFlow's ShapeNet has points only (no meshes, no normals), so the normals are
estimated from the clean clouds. PCA normals have no reliable sign: everything
here treats n and -n as the same normal.
"""
import numpy as np
from scipy.spatial import cKDTree


def pca_normals(points, k=16, nn=None):
    """Unit normals (N, 3): smallest principal direction of the k nearest neighbours."""
    if nn is None:
        nn = cKDTree(points).query(points, k=min(k, len(points)))[1]
    nb = points[nn].astype(np.float64)
    nb -= nb.mean(1, keepdims=True)
    _, vecs = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))
    return vecs[:, :, 0].astype(np.float32)


def normal_variation(normals, nn):
    """1 - largest eigenvalue of mean(n n^T) over the neighbours.

    0 on a plane; sin^2(a / 2) when the neighbours are split evenly between two
    planes whose normals differ by the angle a.
    """
    nb = normals[nn].astype(np.float64)
    vals = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", nb, nb) / nn.shape[1])
    return (1 - vals[:, -1]).astype(np.float32)


def edge_flags(normals, nn, angle_deg=30.0):
    """True where the normals vary like at an edge of at least `angle_deg`."""
    return normal_variation(normals, nn) > np.sin(np.radians(angle_deg) / 2) ** 2


def planar_normals(points, k=16):
    """Edge-preserving normals. Returns (normals, misfit, neighbour indices).

    PCA mixes both sides of an edge. Here each point takes the normal of the PCA plane,
    among those of its k neighbours, that is flattest and passes closest to the point.
    misfit: how badly that plane fits, relative to its size (0 = perfect plane).
    """
    points = np.asarray(points, np.float64)
    nn = cKDTree(points).query(points, k=min(k, len(points)))[1]
    centre = points[nn].mean(1)
    nb = points[nn] - centre[:, None]
    vals, vecs = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb) / nn.shape[1])
    normals = vecs[:, :, 0]
    size = np.sqrt(np.maximum(vals[:, 2], 1e-20))
    offset = np.abs(np.einsum("nki,nki->nk", normals[nn], points[:, None] - centre[nn]))
    cost = (np.sqrt(np.maximum(vals[:, 0], 0))[nn] + offset) / size[nn]
    best = nn[np.arange(len(points)), cost.argmin(1)]
    return normals[best].astype(np.float32), cost.min(1).astype(np.float32), nn


EDGE_K = 8          # neighbours compared for the edge flag
MAX_MISFIT = 0.15   # above this the point lies on no clean plane


def normals_and_edges(points, k=16, angle_deg=30.0):
    """(normals, edge flags, reliable) of a clean cloud.

    reliable: at least half of the neighbours lie on a clean plane. Judging the
    neighbourhood keeps the points right on an edge, whose own fit is often poor.
    Edges are flagged on reliable points only.
    """
    normals, misfit, nn = planar_normals(points, k)
    reliable = (misfit < MAX_MISFIT)[nn].mean(1) >= 0.5
    return normals, edge_flags(normals, nn[:, :EDGE_K], angle_deg) & reliable, reliable


def angular_error(a, b):
    """Angle in degrees between unit normals, ignoring the sign."""
    return np.degrees(np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def sample_edge_weighted(edges, n, fraction, rng):
    """Indices of n points: `fraction` of them drawn from the edge points only, the rest
    from all points. fraction 0 is uniform sampling, as in the original SPVD data."""
    pool = np.flatnonzero(edges)
    n_edge = int(round(fraction * n)) if len(pool) else 0
    parts = [rng.choice(pool, n_edge, replace=n_edge > len(pool))] if n_edge else []
    rest = np.setdiff1d(np.arange(len(edges)), parts[0]) if parts else np.arange(len(edges))
    n_rest = n - n_edge
    return np.concatenate(parts + [rng.choice(rest, n_rest, replace=n_rest > len(rest))])
