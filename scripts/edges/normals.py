"""PCA normals, edge labels and normal errors for point clouds (numpy / scipy, CPU).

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


def normals_and_edges(points, k=16, angle_deg=30.0):
    nn = cKDTree(points).query(points, k=min(k, len(points)))[1]
    normals = pca_normals(points, nn=nn)
    return normals, edge_flags(normals, nn, angle_deg)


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
