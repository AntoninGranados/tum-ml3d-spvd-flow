"""SPVD backbones with optional edge extras, added from outside through hooks.

third_party/SPVD stays unchanged and its checkpoints still load. With every option
off, EdgeSPVD computes exactly what the backbone computes.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_backbone(size, channels=3, voxel_size=0.1):
    """SPVD-S / M / L, matching the released checkpoints. channels=4 adds the
    fixed-point mask of SPVD's super-resolution setup (M and L only). No weight depends on
    voxel_size, so the checkpoints (0.1) load at any size and are then fine-tuned."""
    if size == "S":
        from models.ddpm_unet_attn import SPVUnet
        if channels != 3:
            raise ValueError("SPVD-S always predicts 3 channels: use M or L for stage 2")
        return SPVUnet(voxel_size=voxel_size, in_channels=3, nfs=(32, 64, 128, 256), num_layers=1,
                       attn_chans=8, attn_start=3, pres=1e-5)
    from models.spvd import SPVUnet
    if size == "M":
        return SPVUnet(point_channels=channels, voxel_size=voxel_size, pres=1e-5, num_layers=1,
                       down_blocks=[[(32, 64, 128, 192, 192, 256), (True, True, True, True, False),
                                     (None, None, None, 8, 8)]],
                       up_blocks=[[(256, 192, 192), (True, True), (8, 8), (3, 3)],
                                  [(192, 128, 64, 32), (True, True, False), (None, None, None), (3, 3, 3)]])
    if size == "L":
        return SPVUnet(point_channels=channels, voxel_size=voxel_size, pres=1e-5, num_layers=1)
    raise ValueError(f"unknown size {size!r}")


def fraction_embedding(fraction, dim):
    freq = torch.exp(torch.linspace(0, 6, dim // 2, device=fraction.device))
    x = fraction[:, None].float() * freq
    return torch.cat([x.sin(), x.cos()], -1)


class EdgeSPVD(nn.Module):
    """
    normal_head    unit normal per point from the final point features
    edgeness_head  one logit per voxel (sparse 1x1 conv) from the final voxel features
    fraction_cond  edge-fraction scalar added to the time embedding, so it goes through
                   the same scale / shift blocks. Its last layer starts at zero.

    model((x, t)) returns the noise only, as the SPVD samplers expect, using
    `self.edge_fraction` as the condition. `predict` returns everything.
    """

    def __init__(self, backbone, normal_head=False, edgeness_head=False, fraction_cond=False):
        super().__init__()
        self.backbone = backbone
        self.edge_fraction = 0.0
        self.voxel_size = getattr(backbone, "voxel_size", 0.1)
        self._seen, self._fraction = {}, None
        last = backbone.out_conv if hasattr(backbone, "out_conv") else backbone.conv_out
        nf = last[0].num_features
        self.normal_head = self.edgeness_head = self.fraction_mlp = None
        if normal_head:
            self.normal_head = nn.Sequential(nn.BatchNorm1d(nf), nn.SiLU(), nn.Linear(nf, 2 * nf),
                                             nn.SiLU(), nn.Linear(2 * nf, 3))
            last.register_forward_pre_hook(self._see_points)
        if edgeness_head:
            import torchsparse.nn as spnn
            self.edgeness_head = nn.Sequential(spnn.BatchNorm(nf), spnn.SiLU(), spnn.Conv3d(nf, 1, 1, bias=True))
            stages = backbone.up_stages if hasattr(backbone, "up_stages") else backbone.ups
            stages[-1].register_forward_hook(self._see_voxels)
        if fraction_cond:
            n = backbone.n_temb
            self.fraction_mlp = nn.Sequential(nn.Linear(n, 4 * n), nn.SiLU(), nn.Linear(4 * n, 4 * n))
            nn.init.zeros_(self.fraction_mlp[-1].weight)
            nn.init.zeros_(self.fraction_mlp[-1].bias)
            backbone.emb_mlp.register_forward_hook(self._add_fraction)

    def _see_points(self, module, args):
        self._seen["points"] = args[0]

    def _see_voxels(self, module, args, out):
        self._seen["voxels"] = out[0] if isinstance(out, tuple) else out

    def _add_fraction(self, module, args, emb):
        f = self._fraction
        if f is None:
            f = emb.new_full((len(emb),), self.edge_fraction)
        return emb + self.fraction_mlp(fraction_embedding(f, self.backbone.n_temb))

    def predict(self, inp, fraction=None):
        """dict with noise (N, 3) and, if enabled, normal (N, 3), edge_logit (V,), voxel (V, 4)."""
        self._seen, self._fraction = {}, fraction
        out = {"noise": self.backbone(inp)[:, :3]}
        if self.normal_head is not None:
            out["normal"] = F.normalize(self.normal_head(self._seen["points"]), dim=-1, eps=1e-6)
        if self.edgeness_head is not None:
            v = self.edgeness_head(self._seen["voxels"])
            out["edge_logit"], out["voxel"] = v.F[:, 0], v.C
        self._seen, self._fraction = {}, None
        return out

    def forward(self, inp):
        return self.predict(inp)["noise"]


def load_overlapping(module, state):
    """Loads a checkpoint whose first / last layers may have fewer channels.

    Extra input channels start with zero weights, so a 4-channel stage-2 model
    starts as the 3-channel model it is initialised from.
    """
    own = module.state_dict()
    if own.keys() != state.keys():
        raise ValueError(f"checkpoint does not match the model: {sorted(own.keys() ^ state.keys())[:5]}")
    new = {}
    for k, v in state.items():
        if own[k].shape != v.shape:
            full = torch.zeros_like(own[k]) if v.dim() > 1 else own[k].clone()
            full[tuple(slice(n) for n in v.shape)] = v
            v = full
        new[k] = v
    module.load_state_dict(new)


def backbone_state(path):
    """Backbone weights of an official SPVD checkpoint or of one of train_edges.py."""
    ckpt = torch.load(path, map_location="cpu")
    if "state_dict" in ckpt:
        return ckpt["state_dict"]
    return {k[len("backbone."):]: v for k, v in ckpt["model"].items() if k.startswith("backbone.")}


def build_model(cfg):
    """Model from a training configuration (dict)."""
    return EdgeSPVD(build_backbone(cfg["size"], channels=4 if cfg["stage"] == 2 else 3,
                                   voxel_size=cfg.get("voxel_size", 0.1)),
                    normal_head=cfg["normal_weight"] > 0,
                    edgeness_head=cfg["edgeness_weight"] > 0,
                    fraction_cond=cfg["fraction_cond"])


def load_model(path, size="M"):
    """(model, cfg) from a checkpoint of train_edges.py, or an official SPVD one of the given size."""
    ckpt = torch.load(path, map_location="cpu")
    if "cfg" in ckpt:
        cfg = ckpt["cfg"]
        model = build_model(cfg)
        model.load_state_dict(ckpt["model"])
    else:
        cfg = {"size": size, "stage": 1, "normal_weight": 0, "edgeness_weight": 0, "fraction_cond": False}
        model = build_model(cfg)
        model.backbone.load_state_dict(ckpt["state_dict"])
    return model, cfg


def normal_loss(pred, target, weight):
    """Sign-invariant cosine loss with per-point weights.

    The divisor is at least 1 % of the points, so a batch with (almost) no low
    timesteps contributes little instead of being scaled up.
    """
    loss = 1 - (pred * target).sum(-1).abs()
    return (loss * weight).sum() / weight.sum().clamp(min=0.01 * len(loss))


def low_t_weight(alpha_hat_t, snr_cap=5.0):
    """min(SNR, cap) / cap: 1 at low noise, going to 0 as the shape disappears."""
    return (alpha_hat_t / (1 - alpha_hat_t)).clamp(max=snr_cap) / snr_cap


def voxel_edge_target(voxel, dense, voxel_size=0.1):
    """Share of edge points among the clean points of each voxel, and a mask of voxels with any.

    voxel  (V, 4) integer (batch, x, y, z)
    dense  (B, M, 4) clean points in the frame of the voxel grid, and their edge flag
    """
    b = torch.arange(len(dense), device=dense.device)[:, None].expand(dense.shape[:2])
    cell = torch.floor(dense[..., :3] / voxel_size).long()
    size = 4096
    inside = ((cell >= 0) & (cell < size)).all(-1)

    def key(b, c):
        return ((b * size + c[..., 0]) * size + c[..., 1]) * size + c[..., 2]

    keys, inv = torch.unique(key(b, cell)[inside], return_inverse=True)
    share = torch.zeros(len(keys), device=dense.device)
    share = share.index_add(0, inv, dense[..., 3][inside]) / torch.bincount(inv, minlength=len(keys))
    query = key(voxel[:, 0].long(), voxel[:, 1:].long())
    pos = torch.searchsorted(keys, query).clamp(max=len(keys) - 1)
    return share[pos], keys[pos] == query
