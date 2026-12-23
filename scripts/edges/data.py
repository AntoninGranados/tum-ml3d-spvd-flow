"""ShapeNet (PointFlow) with per-point normals and edge flags next to the noise."""
import multiprocessing as mp
import os
import random
from functools import partial

import numpy as np
import torch
from datasets.shapenet_pointflow_sparse import ShapeNet15kPointCloudsSparseNoisy
from torchsparse import SparseTensor
from torchsparse.utils.quantize import sparse_quantize

from edges.normals import boundary_labels, normals_and_edges, sample_edge_weighted

# SPVD's noise schedules. The official chair model uses "linear"; the airplane model "warm0.1"
# (third_party/SPVD/experiments/ModelArchitecture.ipynb).
SCHEDULES = {"linear": dict(beta_min=1e-4, beta_max=0.02, mode="linear"),
             "warm0.1": dict(beta_min=1e-5, beta_max=0.008, mode="warm0.1")}


class ShapeNetNormals(ShapeNet15kPointCloudsSparseNoisy):
    """Samples with 'normal': a SparseTensor with features (nx, ny, nz, edge flag, reliable).

    Call `load_normals` and `configure` before use.
    """

    def fix_order(self):
        """Same order of shapes on every machine. SPVD lists the files in disk order before
        its fixed shuffle, so "the first 128 shapes" differed from node to node."""
        ids = ["/".join(m) for m in self.all_cate_mids]
        order = sorted(range(len(ids)), key=ids.__getitem__)
        random.Random(38383).shuffle(order)
        self.all_points = self.all_points[order]
        self.train_points, self.test_points = self.all_points[:, :10000], self.all_points[:, 10000:]
        self.all_cate_mids = [self.all_cate_mids[i] for i in order]
        self.cate_idx_lst = [self.cate_idx_lst[i] for i in order]
        return self

    def load_normals(self, cache, k=16, angle_deg=30.0, workers=8, method="planar"):
        """Computes the normals and edge flags of every clean cloud, or reads them from `cache`."""
        ids = np.array(["/".join(m) for m in self.all_cate_mids])
        if os.path.exists(cache):
            z = np.load(cache)
            if (np.array_equal(z["ids"], ids) and int(z["k"]) == k
                    and float(z["angle_deg"]) == angle_deg):
                self.normals, self.edges, self.reliable = z["normals"], z["edges"], z["reliable"]
                print(f"normals read from {cache}")
                return self
        label = {"planar": normals_and_edges, "boundary": boundary_labels}[method]
        with mp.Pool(workers) as pool:
            res = pool.map(partial(label, k=k, angle_deg=angle_deg),
                           list(self.all_points), chunksize=8)
        self.normals = np.stack([r[0] for r in res]).astype(np.float16)
        self.edges = np.stack([r[1] for r in res])
        self.reliable = np.stack([r[2] for r in res])
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        tmp = f"{cache}.{os.getpid()}.tmp.npz"
        np.savez(tmp, ids=ids, k=k, angle_deg=angle_deg, normals=self.normals, edges=self.edges,
                 reliable=self.reliable)
        os.replace(tmp, cache)
        print(f"normals written to {cache}")
        return self

    def configure(self, n_points=2048, fraction=(0.0, 0.0), t_max=1000, coarse_points=0,
                  coarse_jitter=0.0, fixed=False, exact=False):
        """
        fraction       range of the share of points drawn from edges only (0 = uniform)
        t_max          timesteps are drawn from [0, t_max)
        coarse_points  > 0 for stage 2: the first `coarse_points` points are uniform, stay
                       clean and are marked by a 4th input channel (SPVD's super-resolution
                       setup); the others are edge-weighted and noised
        coarse_jitter  std of Gaussian noise on the coarse points, to imitate stage-1 outputs
        fixed          same draw every time (validation)
        exact          `fraction` is the exact share of edge points (see sample_edge_weighted)
        """
        self.opts = n_points, fraction, t_max, coarse_points, coarse_jitter, fixed, exact
        return self

    def __getitem__(self, idx):
        n, (lo, hi), t_max, n_coarse, jitter, fixed, exact = self.opts
        rng = np.random.default_rng(idx if fixed else np.random.randint(2 ** 31))
        # Stage 1 uses SPVD's 10k training points; stage 2 needs all 15k for its dense target.
        clean = self.all_points[idx] if n_coarse else self.train_points[idx]
        edges = self.edges[idx][:len(clean)]
        fraction = rng.uniform(lo, hi)
        t = int(rng.integers(t_max))
        if n_coarse:
            sel = rng.choice(len(clean), n_coarse, replace=False)
            rest = np.setdiff1d(np.arange(len(clean)), sel)
            sel = np.concatenate([sel, rest[sample_edge_weighted(edges[rest], n - n_coarse, fraction, rng, exact)]])
        else:
            sel = sample_edge_weighted(edges, n, fraction, rng, exact)
        x0 = clean[sel].astype(np.float32)
        noise = rng.standard_normal(x0.shape, dtype=np.float32)
        ab = self.noise_scheduler.ᾱ[t]
        pts = (np.sqrt(ab) * x0 + np.sqrt(1 - ab) * noise).astype(np.float32)
        label = np.column_stack([self.normals[idx][sel], edges[sel], self.reliable[idx][sel]]).astype(np.float32)
        item = {"t": torch.tensor(t), "fraction": torch.tensor(fraction, dtype=torch.float)}
        if n_coarse:
            pts[:n_coarse] = x0[:n_coarse] + jitter * rng.standard_normal((n_coarse, 3), dtype=np.float32)
            fixed_mask = (np.arange(n) < n_coarse).astype(np.float32)[:, None]
            pts = np.concatenate([pts, fixed_mask], 1)
            coarse = pts[:n_coarse]
            origin = coarse[:, :3].min(0)
            item["coarse"] = self._sparse(coarse, coarse)[0]
            dense = np.concatenate([clean - origin, edges[:, None]], 1)
            item["dense"] = torch.tensor(dense, dtype=torch.float)
        item["input"], item["noise"], item["normal"] = self._sparse(pts, pts, noise, label)
        return item

    def _sparse(self, pts, *feats):
        xyz = pts[:, :3]
        coords, keep = sparse_quantize(xyz - xyz.min(0, keepdims=True), self.voxel_size, return_index=True)
        coords = torch.tensor(coords, dtype=torch.int)
        return [SparseTensor(coords=coords, feats=torch.tensor(f[keep], dtype=torch.float)) for f in feats]


def make_dataset(root, categories, split, cache_dir, stats=None, k=16, angle_deg=30.0, workers=8,
                 method="planar", schedule="linear"):
    """`stats`: the training dataset, whose mean and std normalise the validation split.
    method: "planar" (normals and edges from the angle between faces) or "boundary"
    (edges only, for thin shapes; use k = 64, angle_deg is ignored)."""
    ds = ShapeNetNormals(
        root_dir=root, categories=list(categories), split=split, tr_sample_size=2048, te_sample_size=2048,
        scale=1.0, normalize_per_shape=False, normalize_std_per_axis=False, random_subsample=True,
        all_points_mean=stats.all_points_mean if stats else None,
        all_points_std=stats.all_points_std if stats else None)
    ds.set_voxel_size(1e-5)
    ds.set_noise_params(n_steps=1000, **SCHEDULES[schedule])
    name = f"{'-'.join(sorted(categories))}-{split}-k{k}-a{angle_deg:g}-{method}.npz"
    return ds.fix_order().load_normals(os.path.join(cache_dir, name), k, angle_deg, workers, method)
