"""Trains SPVD with the optional edge extras. With the default options this is plain SPVD.

    python scripts/train_edges.py --config configs/edges/a_normals.json \
        --data-dir DATA --normals-dir CACHE --out RUN_DIR

Options come from the defaults below, then --config, then the command line.
RUN_DIR/last.pt is written every epoch and training resumes from it.
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchsparse import SparseTensor
from torchsparse.utils.collate import sparse_collate_fn

from edges.data import make_dataset
from edges.model import (backbone_state, build_model, load_overlapping, low_t_weight, normal_loss,
                         voxel_edge_target)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.add_argument
    a("--config", help="JSON file with values for the options below")
    a("--data-dir", required=True, help="ShapeNetCore.v2.PC15k folder")
    a("--normals-dir", required=True, help="cache for the estimated normals and edge flags")
    a("--out", required=True)
    a("--categories", nargs="+", default=["chair"])
    a("--size", default="M", choices=["S", "M", "L"])
    a("--init", default="", help="checkpoint to start from, official or of this script ('' = random weights)")
    a("--voxel-size", type=float, default=0.1, help="of the backbone; the official models use 0.1")
    a("--epochs", type=int, default=2000)
    a("--batch-size", type=int, default=32)
    a("--lr", type=float, default=1e-4)
    a("--workers", type=int, default=6)
    a("--eval-every", type=int, default=5, help="epochs between validations")
    a("--save-every", type=int, default=50, help="epochs between numbered checkpoints")
    a("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    a("--seed", type=int, default=0)
    a("--schedule", default="linear", choices=["linear", "warm0.1"],
      help="noise schedule; use the one of the --init checkpoint (warm0.1 for airplanes)")
    # Normals and edge labels
    a("--normal-weight", type=float, default=0.0, help="> 0 adds the normal head and its loss")
    a("--snr-cap", type=float, default=5.0, help="the normal loss is weighted by min(SNR, cap) / cap")
    a("--edge-loss-weight", type=float, default=1.0, help="weight of edge points in the noise loss")
    a("--edge-method", default="planar", choices=["planar", "boundary"],
      help="boundary: edge labels for thin shapes such as airplanes, without normals (use --normal-k 64)")
    a("--normal-k", type=int, default=16)
    a("--edge-angle", type=float, default=30.0)
    # Edge-weighted data
    a("--edge-fraction", type=float, nargs=2, default=[0.0, 0.0], metavar=("MIN", "MAX"))
    a("--exact-fraction", action=argparse.BooleanOptionalAction, default=False,
      help="the edge fraction is the exact share of edge points in every cloud")
    a("--fraction-cond", action=argparse.BooleanOptionalAction, default=False)
    # Stage 2
    a("--stage", type=int, default=1, choices=[1, 2])
    a("--n-points", type=int, default=2048)
    a("--coarse-points", type=int, default=2048, help="stage 2 only")
    a("--coarse-jitter", type=float, default=0.02, help="stage 2 only")
    a("--t-max", type=int, default=1000)
    a("--edgeness-weight", type=float, default=0.0, help="> 0 adds the per-voxel edge-ness head (stage 2)")
    config = ap.parse_known_args(argv)[0].config
    if config:
        with open(config) as f:
            values = json.load(f)
        unknown = set(values) - {x.dest for x in ap._actions}
        if unknown:
            ap.error(f"unknown options in {config}: {sorted(unknown)}")
        ap.set_defaults(**values)
    args = ap.parse_args(argv)
    if args.edgeness_weight > 0 and args.stage != 2:
        ap.error("--edgeness-weight needs --stage 2")
    if args.edge_method == "boundary" and args.normal_weight > 0:
        ap.error("--edge-method boundary has no normals to train --normal-weight on")
    return args


def join(a, b):
    """One SparseTensor with the clouds of a, then those of b."""
    shift = torch.zeros_like(b.C[:1])
    shift[0, 0] = a.C[:, 0].max() + 1
    return SparseTensor(coords=torch.cat([a.C, b.C + shift]), feats=torch.cat([a.F, b.F]))


def pad_flat(x, voxel_size, resolution=1e-5):
    """None, or a stretched copy of the first cloud when every cloud of the batch spans fewer
    than 16 voxels along some axis: torchsparse then fails (see edges.pipeline.run)."""
    voxels = x.C[:, 1:].amax(0) * resolution / voxel_size
    if (voxels >= 16).all():
        return None
    first = x.C[:, 0] == 0
    c, f = x.C[first], x.F[first].clone()
    scale = (20 * voxel_size / (c[:, 1:].amax(0) * resolution).clamp(min=1e-3)).clamp(min=1)
    f[:, :3] *= scale
    return SparseTensor(coords=torch.cat([c[:, :1], (c[:, 1:] * scale).to(c.dtype)], 1), feats=f)


def compute(model, batch, args, alpha_hat, device):
    """Losses of one batch, and the per-point values used for validation."""
    x, t = batch["input"].to(device), batch["t"].to(device).long()
    noise, label = batch["noise"].to(device).F, batch["normal"].to(device).F
    fraction = batch["fraction"].to(device)
    n = len(x.F)
    point_batch = x.C[:, 0].long()
    inp = x
    if args.edgeness_weight > 0:
        # At inference the edge-ness is read from the coarse cloud alone at t = 0. Those
        # clouds are extra elements of the same batch, so batch norm sees one mixture.
        inp = join(x, batch["coarse"].to(device))
        out = model.predict((inp, torch.cat([t, torch.zeros_like(t)])), torch.cat([fraction, fraction]))
    else:
        extra = pad_flat(x, model.voxel_size)
        if extra is None:
            out = model.predict((inp, t), fraction)
        else:                      # its outputs come last and are dropped by [:n] below
            out = model.predict((join(x, extra), torch.cat([t, t[:1]])), torch.cat([fraction, fraction[:1]]))

    sq = (out["noise"][:n] - noise).pow(2).mean(-1)
    noised = x.F[:, 3] == 0 if args.stage == 2 else torch.ones_like(sq, dtype=torch.bool)
    edge = label[:, 3] > 0.5
    w = torch.where(edge, args.edge_loss_weight, 1.0) * noised
    losses = {"noise": (sq * w).sum() / w.sum()}
    points = {"t": t[point_batch], "sq": sq, "noised": noised, "edge": edge}
    if args.normal_weight > 0:
        pred = out["normal"][:n]
        reliable = label[:, 4]
        losses["normal"] = normal_loss(pred, label[:, :3],
                                       low_t_weight(alpha_hat[t], args.snr_cap)[point_batch] * reliable)
        points["reliable"] = reliable > 0.5
        points["angle"] = torch.rad2deg(torch.acos((pred * label[:, :3]).sum(-1).abs().clamp(max=1)))
    if args.edgeness_weight > 0:
        b = len(t)
        second = out["voxel"][:, 0] >= b
        voxel = out["voxel"][second] - torch.tensor([[b, 0, 0, 0]], device=device, dtype=out["voxel"].dtype)
        target, known = voxel_edge_target(voxel, batch["dense"].to(device), model.voxel_size)
        logit = out["edge_logit"][second]
        losses["edgeness"] = F.binary_cross_entropy_with_logits(logit[known], target[known])
        points["edgeness_correct"] = ((logit[known] > 0) == (target[known] > 0.5)).float()
    losses["total"] = (losses["noise"] + args.normal_weight * losses.get("normal", 0)
                       + args.edgeness_weight * losses.get("edgeness", 0))
    return losses, points


@torch.no_grad()
def validate(model, loader, args, alpha_hat, device, max_batches=0):
    """Unweighted noise MSE (comparable between configurations) and normal errors in degrees."""
    model.eval()
    sums = {}

    def add(name, values):
        s = sums.setdefault(name, [0.0, 0])
        s[0] += values.sum().item()
        s[1] += values.numel()

    for i, batch in enumerate(loader):
        if max_batches and i == max_batches:
            break
        losses, p = compute(model, batch, args, alpha_hat, device)
        add("mse", p["sq"][p["noised"]])
        add("mse_edge", p["sq"][p["noised"] & p["edge"]])
        if "angle" in p:
            for lo, hi in ((0, 20), (20, 100), (100, 300)):
                bin_ = (p["t"] >= lo) & (p["t"] < hi) & p["reliable"]
                add(f"angle_t{lo}-{hi}", p["angle"][bin_])
                add(f"angle_edge_t{lo}-{hi}", p["angle"][bin_ & p["edge"]])
        if "edgeness" in losses:
            add("edgeness_bce", losses["edgeness"])
            add("edgeness_acc", p["edgeness_correct"])
    model.train()
    return {k: round(s / n, 5) for k, (s, n) in sums.items() if n}


def save(path, **content):
    torch.save(content, path + ".tmp")
    os.replace(path + ".tmp", path)


def main(argv=None):
    args = parse_args(argv)
    cfg = vars(args)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps(cfg, indent=1), flush=True)

    common = dict(k=args.normal_k, angle_deg=args.edge_angle, workers=max(args.workers, 1),
                  method=args.edge_method, schedule=args.schedule)
    train = make_dataset(args.data_dir, args.categories, "train", args.normals_dir, **common)
    val = make_dataset(args.data_dir, args.categories, "val", args.normals_dir, stats=train, **common)
    print(f"edge points: train {train.edges.mean():.1%}, val {val.edges.mean():.1%}; reliable normals: {train.reliable.mean():.1%}", flush=True)
    opts = dict(n_points=args.n_points, fraction=args.edge_fraction, t_max=args.t_max,
                coarse_points=args.coarse_points if args.stage == 2 else 0, coarse_jitter=args.coarse_jitter,
                exact=args.exact_fraction)
    train.configure(**opts)
    val.configure(**opts, fixed=True)
    load = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=sparse_collate_fn)
    train_dl = DataLoader(train, shuffle=True, drop_last=True, **load)
    val_dl = DataLoader(val, shuffle=False, **load)

    model = build_model(cfg)
    last = os.path.join(args.out, "last.pt")
    resume = torch.load(last, map_location="cpu") if os.path.exists(last) else None
    if args.init and not resume:
        load_overlapping(model.backbone, backbone_state(args.init))
        print("initialised from", args.init)
    model.to(device).train()
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
          f"{len(train_dl)} steps per epoch", flush=True)

    # Optimiser, schedule and clipping of SPVD's train_generation.py.
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl))
    alpha_hat = torch.as_tensor(train.noise_scheduler.ᾱ, device=device)
    epoch = step = 0
    if resume:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["opt"])
        sched.load_state_dict(resume["sched"])
        epoch, step = resume["epoch"], resume["step"]
        print(f"resumed after epoch {epoch}", flush=True)

    log = open(os.path.join(args.out, "log.jsonl"), "a", buffering=1)

    def record(**row):
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")

    limit = 2 if args.max_steps else 0
    if not resume:
        record(epoch=0, val=validate(model, val_dl, args, alpha_hat, device, limit))
    while epoch < args.epochs and not (args.max_steps and step >= args.max_steps):
        start, sums, count = time.time(), {}, 0
        for batch in train_dl:
            losses, _ = compute(model, batch, args, alpha_hat, device)
            if not torch.isfinite(losses["total"]):
                raise RuntimeError(f"loss is {losses['total'].item()} at step {step}")
            opt.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
            step, count = step + 1, count + 1
            for k, v in losses.items():
                sums[k] = sums.get(k, 0) + v.detach()
            if step in (1, 10, 100) or (args.max_steps and step >= args.max_steps):
                print(f"step {step}: " + ", ".join(f"{k} {v.item():.4f}" for k, v in losses.items())
                      + f", {(time.time() - start) / count:.2f} s/step", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        epoch += 1
        row = dict(epoch=epoch, step=step, seconds=round(time.time() - start, 1),
                   train={k: round(v.item() / count, 5) for k, v in sums.items()})
        if device.type == "cuda":
            row["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if epoch % args.eval_every == 0 or epoch == args.epochs or args.max_steps:
            row["val"] = validate(model, val_dl, args, alpha_hat, device, limit)
        record(**row)
        save(last, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
             epoch=epoch, step=step, cfg=cfg)
        if epoch % args.save_every == 0:
            save(os.path.join(args.out, f"epoch_{epoch}.pt"), model=model.state_dict(), epoch=epoch, cfg=cfg)
    save(os.path.join(args.out, "final.pt"), model=model.state_dict(), epoch=epoch, cfg=cfg)
    print("training done", flush=True)


if __name__ == "__main__":
    main()
