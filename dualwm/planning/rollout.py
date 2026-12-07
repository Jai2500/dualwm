"""The DINO forecast and the DINO-space rollout of DualWM.

The DINO forecast is the head's estimate in the first network call of a chunk, where the fed-back input is zero: one
call per chunk, no decoder and no target encoder. A DINO-space rollout continues it over H chunks:
  chunk 0       the real context: six history frames 0.8 s apart and the current frame, with their latents and, as
                DINO history, the DINO features of each history frame decoded alone (confidence 1);
  chunk k >= 1  no pixels: the history latents and the current frame's latent are zero (the mode that pixel-context
                dropout trains), the DINO history holds the real features of the real frames still in the window and the
                model's own forecasts (with their confidence) for the chunks it predicted; the current frame (the last
                frame of chunk k - 1) belongs to the denoised window and enters with neither pixels nor DINO features.
Candidates that differ only in their actions are rolled out together, with the same noise.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from dualwm.models.dino_head import conf_feed
from dualwm.models.sampler import sample_window

NH, CHUNK = 6, 5                      # history frames; window frames per chunk (the current frame + 4 new ones)
STRIDE = CHUNK - 1                    # new frames per chunk (0.8 s at 5 Hz)
MODEL_HW = (192, 320)


def cos_cells(f, g):
    """(..., D, VH, W) x2 -> (..., VH, W) cosine per cell."""
    return F.cosine_similarity(f, g, dim=-3)


class DinoRollout:
    def __init__(self, model, dtype=torch.bfloat16):
        self.m = model
        self.dev = next(model.unet.parameters()).device
        self.dt = dtype

    @torch.no_grad()
    def encode_frames(self, frames, seed: int, mean: bool = False):
        """(T, H, W, 3) uint8 RGB frames of one camera -> (T, 4, 24, 40) latents (dataset scale). Each frame is resized
        to 192 x 320 (bilinear, no antialiasing) and encoded by the SVD autoencoder; the latent is a posterior sample
        drawn with `seed` (as the training latents), or the posterior mean."""
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.dev).permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0
        x = F.interpolate(x, size=MODEL_HW, mode="bilinear", align_corners=False)
        vae = self.m.vae
        ld = vae.encode(x.to(vae.dtype)).latent_dist
        z = ld.mode() if mean else ld.sample(generator=torch.Generator(device=self.dev).manual_seed(int(seed)))
        return (z * vae.config.scaling_factor).to(self.dt)

    @torch.no_grad()
    def goal_features(self, goal_latent):
        """(4, VH, W) goal latent -> (768, VH, W): z_g = DINO(Dec(goal latent)), decoded as a still clip of the goal frame,
        as the training targets are computed."""
        g = goal_latent[None, None].to(self.dev, self.dt).expand(1, CHUNK, *goal_latent.shape).contiguous()
        return self.m.dino_targets(g)[0, CHUNK - 1].float()

    @torch.no_grad()
    def frame_features(self, latent):
        """(4, VH, W) latent of one frame -> (768, VH, W): its DINO features, the frame decoded alone (DINO history)."""
        return self.m.dino_history(latent[None, None].to(self.dev, self.dt))[0, 0].float()

    @torch.no_grad()
    def rollout(self, ctx_latents, text: str, actions, n_chunks: int, noise_seed: int, feature_cache: dict | None = None):
        """DINO-space rollout of B candidates.

        ctx_latents (7, 4, VH, W) the history frames and the current frame; actions (B, 7 + 4H, 7) normalized rows of the
        history frames, the current frame and the 4H planned frames; noise_seed: the noise of chunk k is drawn from a
        generator seeded with noise_seed * 1009 + k (shared by the candidates); feature_cache: real frames' DINO
        history by context index (filled on first use).
        -> per chunk dict(forecast (B, 5, 768, VH, W), conf (B, 5, 1, VH, W) logits, latents (B, 5, 4, VH, W))."""
        m, dev, dt = self.m, self.dev, self.dt
        B = int(actions.shape[0])
        lat = ctx_latents[None].to(dev, dt)
        act = actions.to(dev, dt)
        cache = {} if feature_cache is None else feature_cache
        buf_f = [lat[:, i].expand(B, *lat.shape[2:]) for i in range(NH + 1)]
        buf_a = [act[:, i] for i in range(NH + 1)]
        buf_ctx = list(range(NH + 1))                       # context index of a real frame, None for a predicted one
        buf_dino, buf_conf = [None] * (NH + 1), [None] * (NH + 1)
        hidx = list(range(-(NH + 1), -1))                   # the 6 entries before the current frame
        nc = int(m.unet.config.in_channels) // 2
        out = []
        for step in range(int(n_chunks)):
            cur_i = NH + step * STRIDE
            if cur_i + CHUNK > act.shape[1]:
                break
            hist = torch.stack([buf_f[i] for i in hidx], 1)
            cur = buf_f[-1]
            if step >= 1:                                   # pixel-free after chunk 0
                hist, cur = torch.zeros_like(hist), torch.zeros_like(cur)
            aw = torch.cat([torch.stack([buf_a[i] for i in hidx], 1), act[:, cur_i:cur_i + CHUNK]], 1)
            for i in hidx:
                if buf_dino[i] is None:                     # a real frame: its features, computed once per window
                    k = buf_ctx[i]
                    if k not in cache:
                        cache[k] = m.dino_history(buf_f[i][:1, None].to(dt))[:, 0].float()
                    buf_dino[i] = cache[k].expand(B, *cache[k].shape[1:])
            dh = torch.stack([buf_dino[i] for i in hidx], 1)
            dhc = torch.stack([conf_feed(buf_conf[i]) if buf_conf[i] is not None else torch.ones_like(dh[:, 0, :1])
                               for i in hidx], 1)
            al = m.action_encoder(aw, [text] * B, m.tokenizer, m.text_encoder, True)
            g = torch.Generator(device=dev).manual_seed(int(noise_seed) * 1009 + step)
            eps = torch.randn((1, CHUNK, nc) + tuple(cur.shape[-2:]), generator=g, device=dev, dtype=torch.float32)
            o = sample_window(m, cur, hist, al, num_frames=CHUNK, num_inference_steps=1, min_guidance_scale=1.0,
                              max_guidance_scale=1.0, feedback="damped", band=None, dino_history=dh,
                              dino_history_conf=dhc, noise_aug_strength=0.0,
                              latents=eps.to(dt).expand(B, *eps.shape[1:]).contiguous())
            fc, fs = o.forecast.float(), o.forecast_conf.float()
            out.append(dict(forecast=fc, conf=fs, latents=o.latents))
            nxt = cur_i + STRIDE
            buf_f.append(o.latents[:, -1].to(dt))
            buf_a.append(act[:, min(nxt, act.shape[1] - 1)])
            buf_ctx.append(None)
            buf_dino.append(fc[:, -1])
            buf_conf.append(fs[:, -1])
        return out
