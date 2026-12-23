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


def boundary_edges(points, k=64, threshold=0.3):
    """Edge flags that also work on thin parts, such as wings.

    The k neighbours of a point inside a face surround it; at an edge or at the rim of a
    thin sheet they lie on one side. Flagged when the centre of the neighbours is further
    away than `threshold` times their radius. A thin wing counts as one sheet, where
    `normals_and_edges` finds no clean plane because both sides mix.
    """
    points = np.asarray(points, np.float64)
    d, nn = cKDTree(points).query(points, k=min(k, len(points)))
    return np.linalg.norm(points[nn].mean(1) - points, axis=1) > threshold * d[:, -1]


def boundary_labels(points, k, angle_deg):
    """Labels of the "boundary" method: edge flags only, without normals."""
    del angle_deg
    return np.zeros(points.shape, np.float32), boundary_edges(points, k), np.ones(len(points), bool)


def spacing_spread(points, k=8):
    """Std of the log distance to the k-th neighbour: how unevenly the points are spread.
    Needs no edge labels, and grows when points concentrate on edges."""
    d = cKDTree(points).query(points, k=k + 1)[0][:, -1]
    return float(np.log(np.maximum(d, 1e-9)).std())


def angular_error(a, b):
    """Angle in degrees between unit normals, ignoring the sign."""
    return np.degrees(np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def sample_edge_weighted(edges, n, fraction, rng, exact=False):
    """Indices of n points: `fraction` of them drawn from the edge points only, the rest
    from all points. fraction 0 is uniform sampling, as in the original SPVD data.

    exact: draw the rest from the other points only, so that `fraction` is the share of
    edge points in the result. Shapes with too few edge points repeat some of them.
    """
    pool = np.flatnonzero(edges)
    n_edge = int(round(fraction * n)) if len(pool) else 0
    parts = [rng.choice(pool, n_edge, replace=n_edge > len(pool))] if n_edge else []
    rest = np.setdiff1d(np.arange(len(edges)), pool if exact else parts[0]) if parts else np.arange(len(edges))
    n_rest = n - n_edge
    return np.concatenate(parts + [rng.choice(rest, n_rest, replace=n_rest > len(rest))])
