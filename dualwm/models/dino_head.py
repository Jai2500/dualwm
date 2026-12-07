"""The DINO head of DualWM and the pieces around it.

The head predicts, from the UNet's decoder features, the DINOv2-B/14 patch features of every window frame (one 768-d
vector per latent cell) and a confidence logit per cell. Its estimate is fed back to the network as extra input
channels (Dino Forcing, Ghosh et al. 2025). In the first denoising call, where the fed-back input is zero, the
estimate is the DINO forecast that the planner uses.

Layout: a frame's latent stacks its V camera views along the height (V x 24 rows of 40 cells for DROID's 192 x 320
views). Features, targets and the fed-back block use the same (D, V*24, 40) layout.

Contents
  DinoPyramidHead  feature pyramid over the four up blocks -> 768-d estimate + confidence logit, with the copy gate
  pyr_readout      run the head on the window frames of a UNet call
  DinoTeacher      frozen DINOv2-B/14 (timm), one patch per latent cell
  ln_cells, df_input, conf_feed, kappa_of, conf_cos_loss
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DINO_DIM = 768                                # DINOv2-B/14 patch features
DF_PROJ = 2048                                # hidden width of the REPA projector
DINO_NAME = "vit_base_patch14_dinov2.lvd142m"
DINO_PATCH = 14                               # pixels per patch = pixels per latent cell at the teacher's input size
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PYR_TAPS = ("up0", "up1", "up2", "up3")       # SVD UNet up-block outputs: 1280 @ 1/4, 1280 @ 1/2, 640 and 320 @ 1/1
PYR_TAP_CHANNELS = {"up0": 1280, "up1": 1280, "up2": 640, "up3": 320}
PYR_WIDTH = 256
GATE_MAX_VIEWS = 4                            # per-view gate bias slots (DROID uses 3)
GATE_BIAS0 = -3.0                             # gated views: m = sigmoid(-3) = 0.047 at the start of training
GATE_BIAS_OFF = -30.0                         # views without the gate (m ~ 1e-13)


def _resize_per_view(x, size, n_views: int):
    """x (N, C, h, w) with n_views views stacked along the height -> (N, C, H, W), resized view by view (bilinear), so
    no view's values leak into its neighbour at the borders."""
    N, C, h, w = x.shape
    H, W = size
    th, TH = h // n_views, H // n_views
    t = x.reshape(N, C, n_views, th, w).permute(0, 2, 1, 3, 4).reshape(N * n_views, C, th, w)
    t = F.interpolate(t, size=(TH, W), mode="bilinear", align_corners=False)
    return t.reshape(N, n_views, C, TH, W).permute(0, 2, 1, 3, 4).reshape(N, C, H, W)


class _ViewBias(nn.Module):
    """The gate logit's per-view bias (its own module, so the state-dict key is `gate_vbias.bias`)."""

    def __init__(self, values):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(values, dtype=torch.float32))


class DinoPyramidHead(nn.Module):
    """The DINO head (supplement, "Head").

    Each up-block output is projected to 256 channels by a 1x1 convolution, resized view by view to the finest grid and
    summed; two 3x3 convolutions with GroupNorm and SiLU follow, then the REPA projector as 1x1 convolutions
    (256 -> 2048 -> 2048 -> 768, SiLU) and a 1x1 convolution on its last hidden layer for the confidence logit.

    Copy gate (gate_views not None): per cell, the estimate's direction moves toward the newest history frame's DINO
    features by m = sigmoid(gate(h) + bias_view), keeping its norm. The gate is closed on views not in gate_views.

    The registration order of the parameters (net, conf, lat, refine, gate, gate_vbias) is that of the trained
    checkpoints; scripts/merge_ema.py pairs EMA tensors with parameters in this order.
    """

    def __init__(self, tap_channels: dict | None = None, proj: int = DF_PROJ, out: int = DINO_DIM,
                 width: int = PYR_WIDTH, view_h: int = 24, gate_views=None):
        super().__init__()
        tap_channels = dict(PYR_TAP_CHANNELS if tap_channels is None else tap_channels)
        # REPA projector (xavier-uniform weights, zero biases) and the zero-initialized confidence convolution:
        # kappa = 1 + exp(0) = 2 everywhere at the start
        self.net = nn.Sequential(nn.Conv2d(width, proj, 1), nn.SiLU(), nn.Conv2d(proj, proj, 1), nn.SiLU(),
                                 nn.Conv2d(proj, out, 1))
        for m in self.net:
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        self.conf = nn.Conv2d(proj, 1, 1)
        nn.init.zeros_(self.conf.weight); nn.init.zeros_(self.conf.bias)
        self.view_h = int(view_h)
        self.taps = tuple(tap_channels)
        self.lat = nn.ModuleDict({t: nn.Conv2d(c, width, 1) for t, c in tap_channels.items()})
        self.refine = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(32, width), nn.SiLU(),
                                    nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(32, width), nn.SiLU())
        for m in list(self.lat.values()) + [m for m in self.refine if isinstance(m, nn.Conv2d)]:
            nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        self.gate = self.gate_vbias = None
        if gate_views is not None:
            gv = set(range(GATE_MAX_VIEWS)) if gate_views == "all" else {int(v) for v in gate_views}
            self.gate = nn.Conv2d(width, 1, 1)
            nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)
            self.gate_vbias = _ViewBias([GATE_BIAS0 if v in gv else GATE_BIAS_OFF for v in range(GATE_MAX_VIEWS)])
        self.gate_stats = None          # mean gate per view in the last call (training log)

    def fuse(self, feats: dict):
        """{tap: (N, C_t, h_t, w_t)} -> (N, width, VH, W): the fused features of every cell."""
        H, W = max((f.shape[-2:] for f in feats.values()), key=lambda s: s[0] * s[1])
        n_views = max(1, H // self.view_h)
        x = None
        for t in self.taps:
            y = self.lat[t](feats[t])
            if tuple(y.shape[-2:]) != (H, W):
                y = _resize_per_view(y, (H, W), n_views)
            x = y if x is None else x + y
        return self.refine(x)

    def predict(self, h):
        """fused features (N, width, VH, W) -> (estimate (N, 768, VH, W), confidence logit (N, 1, VH, W))."""
        hid = self.net[:4](h)
        return self.net[4](hid), self.conf(hid)

    def gated(self, p, h, ctx, T: int):
        """The copy gate: p (N, D, VH, W) the estimate, h (N, width, VH, W) the fused features, ctx (B, D, VH, W) the
        newest history frame's raw DINO features (zeros where the history is dropped) or None, N = B * T
        -> m |p| ctx/|ctx| + (1 - m) p per cell. No gate or no ctx: p unchanged."""
        if self.gate is None or ctx is None:
            return p
        VH = p.shape[-2]
        rows = torch.arange(VH, device=p.device) // self.view_h
        m = torch.sigmoid(self.gate(h).float() + self.gate_vbias.bias.float()[rows].view(1, 1, VH, 1))
        c = F.normalize(ctx.float(), dim=1).repeat_interleave(int(T), 0)
        pf = p.float()
        out = m * pf.norm(dim=1, keepdim=True) * c + (1.0 - m) * pf
        with torch.no_grad():
            V = max(1, VH // self.view_h)
            self.gate_stats = m.view(m.shape[0], 1, V, self.view_h, m.shape[-1]).mean((0, 1, 3, 4)).detach()
        return out.to(p.dtype)


def pyr_readout(head: DinoPyramidHead, feats: dict, n_frames: int, n_hist: int, ctx=None):
    """The head on the window frames of one UNet call.

    feats {tap: (B * n_frames, C, h, w)} the UNet's up-block outputs for all frames (history first); ctx (B, D, VH, W)
    the newest history frame's raw DINO features (for the copy gate) or None
    -> (estimate (B, T, 768, VH, W), confidence logit (B, T, 1, VH, W)), T = n_frames - n_hist."""
    dt = next(head.parameters()).dtype
    fs = {}
    for t in head.taps:
        f = feats[t]
        fs[t] = f.reshape(-1, n_frames, *f.shape[1:])[:, n_hist:].flatten(0, 1).to(dt)
    h = head.fuse(fs)
    T = n_frames - n_hist
    if head.gate is not None and ctx is not None:
        ctx = ctx.to(h.device)
        if ctx.shape[0] * T != h.shape[0]:
            raise ValueError(f"pyr_readout: ctx batch {ctx.shape[0]} x {T} window frames != {h.shape[0]} readouts")
    p, s = head.predict(h)
    p = head.gated(p, h, ctx, T)
    return p.reshape(-1, T, *p.shape[1:]), s.reshape(-1, T, *s.shape[1:])


def head_ctx(hist, n: int):
    """The newest history frame's raw features (B', nh, D, VH, W) -> (n, D, VH, W) for a batch of n (B' = 1 or n, as the
    sampler's guidance branches share one history), or None without a history."""
    if hist is None or hist.shape[1] == 0:
        return None
    c = hist[:, -1]
    return c.expand(n, *c.shape[1:]) if c.shape[0] == 1 and n != 1 else c


class DinoTeacher:
    """Frozen DINOv2-B/14 (timm `vit_base_patch14_dinov2.lvd142m`), kept outside the module tree (not in checkpoints,
    not in the optimizer). A view of h x w latent cells is resized (bicubic) to 14h x 14w pixels, so each patch covers
    one cell; the output is the final-norm patch tokens."""

    def __init__(self, device, hw=(336, 560)):
        import timm
        self.hw = tuple(int(v) for v in hw)
        with torch.random.fork_rng(devices=[]):
            self.m = timm.create_model(DINO_NAME, pretrained=True, img_size=self.hw, num_classes=0).to(device).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, rgb01):
        """(N, 3, H, W) in [0, 1] -> (N, 768, hw / 14)."""
        x = F.interpolate(rgb01.float(), size=self.hw, mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", enabled=False):
            tok = self.m.forward_features(x)[:, self.m.num_prefix_tokens:]
        h, w = self.hw[0] // DINO_PATCH, self.hw[1] // DINO_PATCH
        return tok.transpose(1, 2).reshape(x.shape[0], tok.shape[-1], h, w)


def ln_cells(x):
    """LayerNorm without affine parameters over the feature channels of every cell: (..., C, H, W)."""
    return F.layer_norm(x.movedim(-3, -1), (x.shape[-3],)).movedim(-1, -3)


def df_input(feat, n_frames: int, n_hist: int, dtype):
    """feat (B, T, C, VH, W) fed-back features of the window frames (already normalized) -> the conv_in block
    (B, n_frames, C, VH, W), zeros on the history frames."""
    B, T, C, VH, W = feat.shape
    out = torch.zeros(B, n_frames, C, VH, W, device=feat.device, dtype=dtype)
    out[:, n_hist:] = feat.to(dtype)
    return out


def kappa_of(s):
    """The confidence kappa = 1 + exp(s) >= 1 (VGGT's activation); s clamped at 20 against fp32 overflow."""
    return 1.0 + torch.exp(s.float().clamp(max=20.0))


def conf_feed(s):
    """The fed-back confidence q = 1 - 1/kappa = sigmoid(s), in [0, 1): 0 = no information."""
    return torch.sigmoid(s.float())


def conf_cos_loss(pred, tgt, s, alpha: float = 1.0):
    """The DINO loss: kappa (1 - cos(pred, tgt)) - alpha log kappa per cell (kappa = 1 + exp(s)), mean over cells, then
    over the batch. -> (loss, mean cosine, mean kappa), the last two detached for logging."""
    c = (F.normalize(pred.float(), dim=2) * F.normalize(tgt.float().detach(), dim=2)).sum(2)    # (B, T, VH, W)
    k = kappa_of(s[:, :, 0])
    per = (k * (1.0 - c) - alpha * torch.log(k)).flatten(1).mean(1)
    return per.mean(), c.mean().detach(), k.mean().detach()
