"""How well DINO-space predictions match the real future (the forecast table of the paper's supplement).

For one chunk of a rollout, every prediction is scored by the cosine per latent cell to the DINOv2 features of the real
window frames (the training target: the real latents decoded, then DINOv2), averaged over window frames 1-4 and over
the cells of each camera view:
  copy       the features of the current frame the model is given (in a rollout, its own last generated frame),
             repeated: the "nothing changes" baseline
  x0first    DINO of the denoiser's estimate after the first network call (the one-step latents)
  forecast   the DINO head's estimate in the first call (zero fed-back input): the DINO forecast
  head_last  the head's estimate at the last sampler step
  sample     DINO of the generated frames
A frame on its own is decoded as a still clip of itself (the SVD decoder is temporal).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

VIEW_NAMES = ("ext1", "ext2", "wrist")
PREDICTIONS = ("copy", "x0first", "forecast", "head_last", "sample")


def cos_per_view(pred, real, view_h: int):
    """(1, T, D, VH, W) x2 -> {view: mean cosine over frames 1.. and the view's cells}."""
    c = F.cosine_similarity(pred[0, 1:].float(), real[0, 1:].float(), dim=1)               # (T-1, VH, W)
    n = max(1, c.shape[-2] // view_h)
    names = VIEW_NAMES if n == 3 else tuple(f"view{v}" for v in range(n))
    return {names[v]: float(c[:, v * view_h:(v + 1) * view_h].mean()) for v in range(n)}


@torch.no_grad()
def score_chunk(model, real_window, current, forecast, head_last, sample_latents, x0_first=None) -> dict:
    """real_window (1, T, 4, VH, W) the chunk's real latents (frame 0: the real current frame); current (1, 4, VH, W) the
    current frame the model was given; forecast / head_last (1, T, 768, VH, W); sample_latents / x0_first
    (1, T, 4, VH, W) the generated window and the one-step latents. -> {<prediction>_<view>: cosine}."""
    T = real_window.shape[1]
    real = model.dino_targets(real_window[:, :, :4]).float()
    still = current[:, None, :4].expand(-1, T, -1, -1, -1).contiguous()
    copy = model.dino_targets(still).float()[:, :1].expand(-1, T, -1, -1, -1)
    preds = {"copy": copy, "forecast": forecast, "head_last": head_last,
             "sample": model.dino_targets(sample_latents[:, :, :4]).float()}
    if x0_first is not None:
        preds["x0first"] = model.dino_targets(x0_first[:, :, :4]).float()
    out = {}
    for name, f in preds.items():
        out.update({f"{name}_{v}": c for v, c in cos_per_view(f, real, model.view_h).items()})
    return out
