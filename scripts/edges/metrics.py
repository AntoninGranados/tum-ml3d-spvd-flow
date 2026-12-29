"""Edge metrics between a predicted cloud and a dense reference cloud."""
import numpy as np
from scipy.spatial import cKDTree

from edges.normals import normals_and_edges, spacing_spread


def chamfer(a, b):
    """Mean nearest-neighbour distance, averaged over both directions (nan if a set is empty)."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float((cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) / 2)


def edge_metrics(pred, pred_edge, ref, ref_edge, eps=0.05):
    """`pred_edge` / `ref_edge` are boolean edge flags.

    edge_cd      Chamfer distance between edge points only
    edge_to_pred mean distance from reference edge points to the whole prediction
                 (does not depend on how the predicted points were flagged)
    edge_recall  share of reference edge points with a predicted point within eps
    cd           Chamfer distance of the full clouds
    flat_hole / flat_hole_p99
                 radius of the largest empty disk on flat reference regions (and the
                 99th percentile of the same distance, less sensitive to one point)
    """
    out = {"cd": chamfer(pred, ref), "edge_cd": chamfer(pred[pred_edge], ref[ref_edge])}
    if ref_edge.any() and len(pred):
        d = cKDTree(pred).query(ref[ref_edge])[0]
        out.update(edge_to_pred=float(d.mean()), edge_recall=float((d < eps).mean()))
    else:
        out.update(edge_to_pred=float("nan"), edge_recall=float("nan"))
    if (~ref_edge).any() and len(pred):
        d = cKDTree(pred).query(ref[~ref_edge])[0]
        out.update(flat_hole=float(d.max()), flat_hole_p99=float(np.percentile(d, 99)))
    else:
        out.update(flat_hole=float("nan"), flat_hole_p99=float("nan"))
    return out


def recon_scores(item, eps):
    """edge_metrics of (points, clean cloud, its edge flags), and the share of points on edges.

    A predicted point is an edge point if its nearest clean point is one, so the result
    does not depend on normals estimated from clouds of different density.
    """
    points, ref, ref_edges = item
    on_edge = ref_edges[cKDTree(ref).query(points)[1]]
    return {**edge_metrics(points, on_edge, ref, ref_edges, eps), "edge_share": float(on_edge.mean())}


def flagged_share(points):
    """Share of points flagged as edges using the cloud itself (no reference needed)."""
    return float(normals_and_edges(points)[1].mean())


def blur_measure(points, k=8, q=25):
    """Thickness of the surface: RMS distance of the k nearest neighbours to their own plane, at
    the lower quartile over the points.

    With 16 neighbours and the median, thin wings read as blurry (both sides mix) and the
    value depends on how the points are spread. With 8 and the lower quartile, real planes
    sampled uniformly or with 50% edge points give the same values, at every noise level.
    """
    nb = points[cKDTree(points).query(points, k=k)[1]].astype(np.float64)
    nb -= nb.mean(1, keepdims=True)
    val = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", nb, nb) / k)[:, 0]
    return float(np.percentile(np.sqrt(np.maximum(val, 0)), q))


def wing_thickness(points, k=24):
    """(thickness, share of points near the middle) of the outer wings of an airplane.

    Height above a plane fitted to the k neighbours seen from above, so both sides of the
    wing are in it. Real wings: about 0.03 and 0.26-0.30. A wing collapsed to one sheet is much
    thinner; two sides blurred into one are thicker, with 0.36 of the points in the middle.
    """
    x = points[:, 0] - np.median(points[:, 0])
    half = np.percentile(np.abs(x), 99.5)
    p = points[(np.abs(x) > 0.4 * half) & (np.abs(x) < 0.85 * half)].astype(np.float64)
    if len(p) < 2 * k:
        return float("nan"), float("nan")
    nb = p[cKDTree(p[:, [0, 2]]).query(p[:, [0, 2]], k=k)[1]]
    nb -= nb.mean(1, keepdims=True)
    a = np.concatenate([nb[:, :, [0, 2]], np.ones((*nb.shape[:2], 1))], 2)
    gram = np.einsum("nki,nkj->nij", a, a) + 1e-9 * np.eye(3)
    fit = np.linalg.solve(gram, np.einsum("nki,nk->ni", a, nb[:, :, 1])[..., None])
    r = nb[:, :, 1] - (a @ fit)[..., 0]
    s = np.sqrt((r ** 2).mean(1))
    return float(np.median(s)), float(np.median((np.abs(r) < 0.5 * s[:, None]).mean(1)))


def shape_stats(points):
    """Measures of one cloud that need no reference."""
    wing, middle = wing_thickness(points)
    return {"thickness": blur_measure(points), "spread": spacing_spread(points), "wing": wing, "wing_middle": middle}
