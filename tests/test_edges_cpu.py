"""CPU tests of the edge code: python tests/test_edges_cpu.py [units] [training] [sharpen]

torchsparse needs CUDA, so the sparse backbone is replaced by a small stand-in with
the same interface. Everything else (labels, data, losses, heads, training loop,
resume, stage-2 allocation, sampling, snapping, evaluation) is the real code, run on
random boxes stored like ShapeNet. The real backbone is only tested on a GPU node:
slurm/train_edges.sh runs every configuration for a few steps before training.
"""
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "third_party/SPVD")]


class SparseTensor:
    def __init__(self, feats, coords, stride=1):
        self.F, self.C = feats, coords

    def to(self, device):
        return SparseTensor(self.F.to(device), self.C.to(device))


def quantize(coords, voxel_size, return_index=False):
    c = np.floor(coords / voxel_size).astype(np.int32)
    _, i = np.unique(c, axis=0, return_index=True)
    return (c[i], i) if return_index else c[i]


def quantize_batch(coords, voxel_size, return_index, return_batch_index):
    b = torch.arange(len(coords)).repeat_interleave(coords.shape[1])[:, None]
    c = torch.cat([b, torch.floor(coords / voxel_size).long().reshape(-1, 3)], 1).numpy()
    _, i = np.unique(c, axis=0, return_index=True)
    return torch.tensor(c[i]), torch.tensor(i)


def collate(items):
    out = {}
    for k in items[0]:
        v = [it[k] for it in items]
        if isinstance(v[0], SparseTensor):
            c = torch.cat([torch.cat([torch.full((len(x.C), 1), i, dtype=torch.int), x.C], 1) for i, x in enumerate(v)])
            out[k] = SparseTensor(torch.cat([x.F for x in v]), c)
        else:
            out[k] = torch.stack(v)
    return out


class Pointwise(nn.Module):
    """Applies a dense layer to the features of a SparseTensor."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        return SparseTensor(self.layer(x.F), x.C)


class Stage(nn.Module):
    def forward(self, x, z):
        return x, z


class Backbone(nn.Module):
    """Same attributes, inputs and outputs as models.spvd.SPVUnet."""
    def __init__(self, channels=3, voxel_size=0.1, n=16):
        super().__init__()
        self.voxel_size = voxel_size
        self.n_temb = n
        self.emb_mlp = nn.Linear(n, 4 * n)
        self.inp = nn.Linear(channels + 4 * n, n)
        self.up_stages = nn.ModuleList([Stage()])
        self.out_conv = nn.Sequential(nn.BatchNorm1d(n), nn.SiLU(), nn.Linear(n, channels, bias=False))

    def forward(self, inp):
        x, t = inp
        b = x.C[:, 0].long()
        assert b.max() + 1 == len(t)
        emb = self.emb_mlp(torch.sin(t[:, None] * torch.arange(1, self.n_temb + 1) / 1000))
        z = self.inp(torch.cat([x.F, emb[b]], 1))
        cell = torch.cat([x.C[:, :1], torch.floor(x.C[:, 1:] * 1e-5 / self.voxel_size).int()], 1)
        cells, inv = torch.unique(cell, dim=0, return_inverse=True)
        mean = torch.zeros(len(cells), z.shape[1]).index_add(0, inv, z) / torch.bincount(inv)[:, None]
        v, _ = self.up_stages[-1](SparseTensor(mean, cells), z)
        return self.out_conv(z + v.F[inv])


def install_stubs():
    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m
    spnn = module("torchsparse.nn", BatchNorm=lambda n: Pointwise(nn.BatchNorm1d(n)),
                  SiLU=lambda: Pointwise(nn.SiLU()),
                  Conv3d=lambda i, o, k, bias: Pointwise(nn.Linear(i, o, bias=bias)))
    module("torchsparse", SparseTensor=SparseTensor, nn=spnn)
    module("torchsparse.utils")
    module("torchsparse.utils.quantize", sparse_quantize=quantize)
    module("torchsparse.utils.collate", sparse_collate_fn=collate)
    module("models")
    module("models.sparse_utils", batch_sparse_quantize_torch=quantize_batch)
    import edges.model
    edges.model.build_backbone = lambda size, channels=3, voxel_size=0.1: Backbone(channels, voxel_size)


def box(n, half, rng):
    """Uniform points on a box surface, their normals and distances to the nearest box edge."""
    half = np.asarray(half, float)
    area = np.array([half[1] * half[2], half[0] * half[2], half[0] * half[1]])
    axis = rng.choice(3, n, p=area / area.sum())
    p = rng.uniform(-1, 1, (n, 3)) * half
    normal = np.zeros((n, 3))
    sign = rng.choice([-1, 1], n)
    p[np.arange(n), axis], normal[np.arange(n), axis] = sign * half[axis], sign
    gap = half - np.abs(p)
    gap[np.arange(n), axis] = np.inf
    return p, normal, gap.min(1)


def edge_distance(p, half):
    """Distance to the nearest edge of the box: hypot of the two smallest |half - |p||."""
    gap = np.sort(np.abs(np.asarray(half) - np.abs(p)), 1)
    return np.hypot(gap[:, 0], gap[:, 1])


def test_geometry():
    from edges.normals import angular_error, normals_and_edges, pca_normals, sample_edge_weighted
    from edges.pipeline import allocate
    from edges.snap import snap_edges
    from edges.metrics import edge_metrics
    rng = np.random.default_rng(0)
    half = (1.0, 0.8, 0.6)
    p, true, gap = box(15000, half, rng)
    normals, edges, reliable = normals_and_edges(p)
    pca = pca_normals(p)
    near = gap < 0.06
    assert angular_error(normals[near], true[near]).mean() < 0.5 * angular_error(pca[near], true[near]).mean()
    assert reliable.mean() > 0.95
    assert np.median(angular_error(normals[gap > 0.15], true[gap > 0.15])) < 0.1
    assert edges[gap < 0.015].mean() > 0.85 and edges[gap > 0.15].mean() < 0.01
    sel = sample_edge_weighted(edges, 2048, 0.5, rng)
    assert len(np.unique(sel)) == 2048 and edges[sel].mean() > 0.5

    # Snapping noisy points with the true normals: edges get sharper, flat parts do not move.
    q, qn, qgap = box(4096, half, rng)
    noisy = q + rng.normal(0, 0.015, q.shape)
    out, moved = snap_edges(noisy, qn, voxel=0.3, radius=0.08)
    before, after = edge_distance(noisy[moved], half).mean(), edge_distance(out[moved], half).mean()
    print(f"snapping: {moved.mean():.1%} moved, distance to the true edge {before:.4f} -> {after:.4f}")
    assert moved[qgap < 0.03].mean() > 0.7 and not moved[qgap > 0.15].any()
    assert after < 0.3 * before
    assert np.array_equal(out[~moved], noisy[~moved].astype(np.float32))
    m = edge_metrics(p[edges], np.ones(edges.sum(), bool), p, edges)
    assert m["edge_cd"] == 0 and m["edge_recall"] == 1 and m["flat_hole"] > 0.3

    n = allocate([0.9, 0.5, 0.01], 1000, gamma=1, floor=0.1)
    assert n.sum() == 1000 and n[0] > n[1] > n[2] > 0
    assert (allocate([0.9, 0.5, 0.0], 999, gamma=0) == 333).all()


def test_boundary_edges():
    from edges.normals import boundary_edges, sample_edge_weighted, spacing_spread
    rng = np.random.default_rng(0)
    # A thin wing: both sides are closer to each other than the neighbours are.
    p = np.column_stack([rng.uniform(-1, 1, 15000), rng.uniform(-0.4, 0.4, 15000), rng.choice([-0.003, 0.003], 15000)])
    rim = np.minimum(1 - np.abs(p[:, 0]), 0.4 - np.abs(p[:, 1]))
    e = boundary_edges(p)
    assert e[rim < 0.005].mean() > 0.95 and e[rim > 0.05].mean() < 0.01
    q = rng.normal(size=(15000, 3))
    assert boundary_edges(q / np.linalg.norm(q, axis=1, keepdims=True)).mean() < 0.01     # smooth: no edges
    sel = sample_edge_weighted(e, 2048, 0.5, rng, exact=True)
    assert len(sel) == 2048 and e[sel].sum() == 1024
    assert len(set(sel)) == 2048 or e.sum() < 1024
    assert spacing_spread(p[sel]) > spacing_spread(p[:2048])


def write_shapenet(root):
    rng = np.random.default_rng(1)
    for split, count in (("train", 12), ("val", 4)):
        d = root / "data/03001627" / split
        d.mkdir(parents=True)
        for i in range(count):
            np.save(d / f"{i}.npy", box(15000, rng.uniform(0.2, 0.5, 3), rng)[0].astype(np.float32))


def test_options_off_is_plain_spvd():
    from edges.model import EdgeSPVD, low_t_weight, normal_loss, load_overlapping
    b = Backbone().eval()
    c = torch.cat([torch.zeros(50, 1), torch.randint(0, 100000, (50, 3))], 1).int()
    x = SparseTensor(torch.randn(50, 3), c)
    t = torch.tensor([10])
    ref = b((x, t))
    assert torch.equal(EdgeSPVD(b)((x, t)), ref)
    # The fraction condition starts as a no-op, for any fraction.
    assert torch.equal(EdgeSPVD(b, fraction_cond=True).predict((x, t), torch.tensor([0.5]))["noise"], ref)
    wide = Backbone(4)
    load_overlapping(wide, b.state_dict())
    x4 = SparseTensor(torch.cat([x.F, torch.ones(50, 1)], 1), c)
    wide.eval()
    # The first layer sees 4 channels before the time embedding here, so only check the shapes.
    assert wide((x4, t)).shape == (50, 4)
    n = nn.functional.normalize(torch.randn(10, 3), dim=-1)
    assert normal_loss(n, -n, torch.ones(10)).abs() < 1e-6
    w = low_t_weight(torch.tensor([0.9999, 0.5, 1e-4]))
    assert w[0] == 1 and w[0] > w[1] > w[2]


def test_voxel_target():
    from edges.model import voxel_edge_target
    dense = torch.tensor([[[0.05, 0.05, 0.05, 1.0], [0.06, 0.05, 0.05, 0.0], [0.25, 0.05, 0.05, 1.0]]])
    voxel = torch.tensor([[0, 0, 0, 0], [0, 2, 0, 0], [0, 5, 0, 0]])
    share, known = voxel_edge_target(voxel, dense)
    assert share[:2].tolist() == [0.5, 1.0] and known.tolist() == [True, True, False]


def test_training_and_inference(tmp):
    import train_edges
    from edges.model import load_model
    from edges.pipeline import refine, stage1, stage2
    write_shapenet(tmp)
    small = {"c_cascade": ["--n-points", "1024", "--coarse-points", "256"]}
    common = ["--data-dir", str(tmp / "data"), "--normals-dir", str(tmp / "normals"),
              "--batch-size", "4", "--workers", "0"]
    models = {}
    for name in ("a_normals", "b_edge_data", "c_cascade", "d_edge50", "d_uniform"):
        print("==", name)
        run = ["--config", str(ROOT / f"configs/edges/{name}.json"), "--out", str(tmp / name),
               *common, *small.get(name, [])]
        train_edges.main(run + ["--max-steps", "3"])
        rows = [json.loads(r) for r in open(tmp / name / "log.jsonl")]
        assert rows[-1]["step"] == 3 and np.isfinite(rows[-1]["train"]["total"])
        train_edges.main(run + ["--max-steps", "5"])       # resumes at step 3
        assert json.loads(open(tmp / name / "log.jsonl").readlines()[-1])["step"] == 5
        models[name] = load_model(str(tmp / name / "final.pt"))[0].eval()

    from edges.pipeline import run

    class Flat:                    # torchsparse fails when every cloud is flat
        def predict(self, inp):
            assert inp[0].C[:, 1:].max(0).values.min() >= 150000      # 15 voxels of 0.1
            return {"noise": inp[0].F[:, :3]}
    flat = torch.rand(3, 64, 3) * torch.tensor([1.0, 0.5, 1.0])
    assert torch.equal(run(Flat(), flat, 0)["noise"], flat)

    torch.manual_seed(0)
    x = stage1(models["a_normals"], 2, 256, steps=5, device="cpu")
    assert x.shape == (2, 256, 3) and torch.isfinite(x).all()
    dense = stage2(models["c_cascade"], x, budget=500, t0=20)
    assert dense.shape == (2, 756, 3) and torch.equal(dense[:, :256], x)
    for v in json.load(open(ROOT / "configs/edges/ablation.json")):
        v = {**v, "budget": 300, "t0": min(v.get("t0", 60), 10)}
        p, n, _ = refine(x, v, models["a_normals"], models["c_cascade"])
        assert p.shape == n.shape == (2, 556 if v.get("stage2") else 256, 3), v["name"]

    import eval_edges
    sys.argv = ["eval_edges.py", "--stage1", str(tmp / "a_normals/final.pt"), "--stage2", str(tmp / "c_cascade/final.pt"),
                "--data-dir", str(tmp / "data"), "--normals-dir", str(tmp / "normals"), "--out", str(tmp / "eval.json"),
                "--n-recon", "2", "--n-points", "256", "--recon-t", "5", "--workers", "1"]
    eval_edges.main()
    assert len(json.load(open(tmp / "eval.json"))["results"]) == 17

    test_comparison(tmp)
    np.savez(tmp / "clouds.npz", points=x.numpy())
    subprocess.run([sys.executable, str(ROOT / "scripts/snap_edges.py"), str(tmp / "clouds.npz"),
                    str(tmp / "snapped.npz")], check=True)
    assert np.load(tmp / "snapped.npz")["points"].shape == (2, 256, 3)


def stub_metrics():
    """The CUDA metrics are replaced by torch.cdist; SPVD's 1-NNA code is the real one."""
    def cham(a, b):
        d = torch.cdist(a, b) ** 2
        return d.min(2).values, d.min(1).values
    for name, attrs in (("metrics.PyTorchEMD", {}), ("metrics.PyTorchEMD.emd", {"earth_mover_distance":
                         lambda a, b, transpose: cham(a, b)[0].mean(1)}),
                        ("metrics.chamfer_dist", {"ChamferFunction": types.SimpleNamespace(apply=cham)}),
                        ("metrics.fscore", {"fscore": None})):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__dict__.update(attrs)


def test_comparison(tmp):
    stub_metrics()
    import compare_edges
    a = torch.rand(5, 64, 3)

    def limited(x):
        if len(x) > 2:
            raise torch.cuda.OutOfMemoryError
        return 2 * x
    assert torch.equal(compare_edges.split_on_oom(limited, a), 2 * a)
    full, half = compare_edges.distances(a, a.clone(), batch=2), compare_edges.distances(a, a, symmetric=True, batch=2)
    assert torch.allclose(full[0], half[0], atol=1e-6)

    from edges.data import make_dataset
    order = os.listdir
    try:
        ids = []
        for reverse in (False, True):
            os.listdir = lambda p: sorted(order(p), reverse=reverse)
            ds = make_dataset(str(tmp / "data"), ["chair"], "val", str(tmp / "normals"), workers=1)
            ids.append(ds.all_cate_mids)
            raw = np.load(tmp / "data" / ds.all_cate_mids[0][0] / (ds.all_cate_mids[0][1] + ".npy"))
            assert np.allclose(ds.all_points[0] * ds.all_points_std + ds.all_points_mean, raw, atol=1e-5)
        assert ids[0] == ids[1], "the order of the shapes depends on the disk"
    finally:
        os.listdir = order

    sys.argv = ["compare_edges.py", "--official", str(tmp / "a_normals/final.pt"),
                "--edge-data", str(tmp / "b_edge_data/final.pt"), "--cascade", str(tmp / "c_cascade/final.pt"),
                "--data-dir", str(tmp / "data"), "--normals-dir", str(tmp / "normals"), "--out", str(tmp / "cmp.json"),
                "--n-recon", "2", "--n-points", "128", "--recon-t", "5", "--steps", "3", "--seeds", "2", "--workers", "1"]
    compare_edges.main()
    res = json.load(open(tmp / "cmp.json"))
    assert len(res["recon"]) == 6 and len(res["gen"]) == 9
    assert all(0 <= r["uniform_1nna_CD"] <= 1 for r in res["gen"])

    import compare_density
    from edges import pipeline
    pipeline.use_schedule("linear")
    assert torch.allclose(pipeline.ALPHA_HAT, torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000), 0))
    sys.argv = ["compare_density.py", "--schedule", "warm0.1", "--model", f"official={tmp / 'd_uniform/final.pt'}", "--model",
                f"edge50={tmp / 'd_edge50/final.pt'}", "--categories", "chair", "--data-dir", str(tmp / "data"),
                "--normals-dir", str(tmp / "normals"), "--out", str(tmp / "density.json"), "--n-points", "128",
                "--recon-t", "5", "--steps", "3", "--seeds", "2", "--workers", "1"]
    compare_density.main()
    res = json.load(open(tmp / "density.json"))
    assert len(res["recon"]) == 4 and len(res["gen"]) == 4 and "edges_1nna_EMD" in res["gen"][0]


def test_sharpen_units():
    from edges import pipeline
    from edges.metrics import blur_measure, wing_thickness
    from train_edges import pad_flat
    rng = np.random.default_rng(0)
    sheet = np.column_stack([rng.uniform(-1, 1, 2048), np.zeros(2048), rng.uniform(-1, 1, 2048)])
    got = [blur_measure(sheet + s * rng.standard_normal(sheet.shape)) for s in (0, 0.01, 0.02, 0.04)]
    assert got[0] < 1e-6 and np.all(np.diff(got) > 0)
    wing = sheet + 0.03 * np.sign(rng.standard_normal(2048))[:, None] * [0, 1, 0]
    assert abs(wing_thickness(wing)[0] - 0.03) < 0.003 and wing_thickness(sheet)[0] < 1e-6
    assert wing_thickness(wing)[1] < 0.2 < wing_thickness(sheet + 0.03 * rng.standard_normal(sheet.shape))[1]

    # Noise already in the cloud counts towards the level of the timestep.
    pipeline.use_schedule("warm0.1")
    seen = []

    class Zero:
        voxel_size = 0.001         # small enough that no cloud counts as flat

        def predict(self, inp):
            seen.append(inp[0].F.std().item())
            return {"noise": torch.zeros_like(inp[0].F)}
    torch.manual_seed(0)
    pipeline.sharpen(Zero(), 0.05 * torch.randn(2, 2048, 3), 20, blur=0.05)
    assert len(seen) == 20 and abs(seen[0] - (1 - pipeline.ALPHA_HAT[19].item()) ** 0.5) < 0.003

    # Training batches that are too flat get a stretched copy; the limit follows the voxel size.
    c = torch.cat([torch.arange(2).repeat_interleave(100)[:, None], torch.randint(0, 100000, (200, 3))], 1).int()
    c[:, 1:] += c[:, 1:].max(0).values == 0
    x = SparseTensor(torch.randn(200, 3), c)
    assert pad_flat(x, 0.05) is None                            # 1.0 is 20 voxels
    extra = pad_flat(x, 0.1)                                    # 10 voxels
    assert extra.C.shape == (100, 4) and extra.C[:, 1:].amax(0).min() >= 16 * 0.1 / 1e-5


def test_sharpen(tmp):
    stub_metrics()
    import compare_sharpen
    import train_edges
    from edges.model import backbone_state, load_model
    write_shapenet(tmp)
    common = ["--data-dir", str(tmp / "data"), "--normals-dir", str(tmp / "normals"), "--workers", "0",
              "--batch-size", "4", "--categories", "chair"]

    def fit(name, *options):
        train_edges.main(["--config", str(ROOT / f"configs/edges/{name}.json"), "--out", str(tmp / name),
                          "--max-steps", "3", *common, *options])
        return str(tmp / name / "final.pt")
    base = fit("d_edge50")
    sharp = {n: fit(f"e_sharp{n}", "--init", base) for n in ("07", "10")}
    assert [load_model(p)[0].voxel_size for p in sharp.values()] == [0.07, 0.1]
    assert load_model(base)[0].voxel_size == 0.1 and "out_conv.2.weight" in backbone_state(base)

    argv = ["compare_sharpen.py", "--official", base, "--start", base, "--model", f"sharp07={sharp['07']}",
            "--model", f"sharp10={sharp['10']}", "--categories", "chair", "--data-dir", str(tmp / "data"),
            "--normals-dir", str(tmp / "normals"), "--out", str(tmp / "sharpen"), "--n-points", "256", "--seeds", "2",
            "--ddim-steps", "3", "--ddpm-steps", "4", "--recon-t", "5", "--t0", "4", "2", "--workers", "1"]
    for phase in ("sampler", "sharpen", "sharpen"):             # the last one finds everything done
        sys.argv = argv + ["--phase", phase]
        compare_sharpen.main()
    res = json.load(open(tmp / "sharpen/results.json"))
    assert len(res["gen"]) == 3 * 2 + 2 * 2 * 2 and len(res["recon"]) == 2 + 2 * 2 * 2
    assert set(res["summary"]) == {"sharp07_t4", "sharp10_t4"} and len(res["summary"]["sharp07_t4"]["1nna_change"]["edges_1nna_CD"]) == 2
    assert {np.load(p).shape for p in (tmp / "sharpen/clouds").glob("*.npy")} == {(4, 256, 3)}
    assert (tmp / "sharpen/recon.png").exists() and (tmp / "sharpen/gen.png").exists()


if __name__ == "__main__":
    install_stubs()
    os.chdir(ROOT)
    parts = sys.argv[1:] or ["units", "training", "sharpen"]
    if "units" in parts:
        test_geometry()
        test_boundary_edges()
        test_options_off_is_plain_spvd()
        test_voxel_target()
        test_sharpen_units()
    if "training" in parts:
        with tempfile.TemporaryDirectory() as tmp:
            test_training_and_inference(Path(tmp))
    if "sharpen" in parts:
        with tempfile.TemporaryDirectory() as tmp:
            test_sharpen(Path(tmp))
    print("CPU tests passed:", *parts)
