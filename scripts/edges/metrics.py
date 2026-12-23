"""Edge metrics between a predicted cloud and a dense reference cloud."""
import numpy as np
from scipy.spatial import cKDTree

from edges.normals import normals_and_edges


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
