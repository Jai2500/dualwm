"""Video sampling with DualWM: Euler steps on SVD's Karras schedule, classifier-free guidance on the actions and text,
and the DINO head's estimate fed back to the network.

Feedback schedules (`feedback`, and the noise-level band `band` = (sigma_lo, sigma_hi) or None for every step):
  damped   (default) the fed-back input is a running state that starts at the DINO forecast (the first call's estimate)
           and moves toward each new estimate by the Euler step fraction w_i = 1 - sigma_{i+1} / sigma_i; it is fed only
           inside the band [1, 20] ("damped band feedback")
  chain    the previous step's estimate (the reference sampler of Dino Forcing with band=None; "band feedback" with a band)
  forecast the first call's estimate at every step inside the band
  none     zeros at every step
  oracle   the real window's DINO features (`oracle_features`, confidence 1) inside the band (a diagnostic)
Zeros are fed at the first step and outside the band. Each guidance branch keeps its own state.
A model without the DINO head (the video-only base model) is sampled the same way, without the DINO block.

Every input frame of the network is [x_t or history latent 4 | current-frame latent 4 | DINO 768 | confidence 1]. The
history frames' DINO channels carry the DINO history (`dino_history`, their raw DINOv2 features, LayerNorm'd here,
confidence 1 unless `dino_history_conf` is given); the window frames' carry the fed-back estimate.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from dualwm.models.dino_head import conf_feed, df_input, head_ctx, ln_cells, pyr_readout

FEEDBACK = ("damped", "chain", "forecast", "none", "oracle")
DEFAULT_BAND = (1.0, 20.0)


@dataclass
class SampleOut:
    latents: torch.Tensor            # (B, T, 4, VH, W) sampled window latents (dataset scale), current frame first
    forecast: torch.Tensor | None    # (B, T, 768, VH, W) the DINO forecast: the first call's estimate (conditional branch)
    forecast_conf: torch.Tensor | None   # (B, T, 1, VH, W) its confidence logit
    last_estimate: torch.Tensor | None   # (B, T, 768, VH, W) the last step's estimate (conditional branch)
    x0_first: torch.Tensor | None = None  # (B, T, 4, VH, W) float32 guided x0 after the first call (the one-step latents)
    x0_last: torch.Tensor | None = None   # (B, T, 4, VH, W) float32 guided x0 at the last step (return_x0=True)


def _append_dims(x, target_dims):
    return x[(...,) + (None,) * (target_dims - x.ndim)]


@torch.no_grad()
def sample_window(model, current_latent, history, action_hidden, *, num_frames: int = 5,
                  num_inference_steps: int = 50, min_guidance_scale: float = 1.0, max_guidance_scale: float = 2.0,
                  feedback: str = "damped", band=DEFAULT_BAND, dino_history=None, dino_history_conf=None,
                  oracle_features=None, return_x0: bool = False, noise_aug_strength: float = 0.02, fps: int = 7,
                  motion_bucket_id: int = 127, generator=None, latents=None) -> SampleOut:
    """Sample one window (the current frame and the next num_frames - 1 frames).

    current_latent (B, 4, VH, W) and history (B, nh, 4, VH, W): dataset-scale latents of the current frame and the
    history frames; action_hidden (B, nh + num_frames, 1024): model.action_encoder's output for the window's actions
    and text; dino_history (B or 1, nh, 768, VH, W): raw DINO features of the history frames (model.dino_history), or
    None for zeros; dino_history_conf (B or 1, nh, 1, VH, W) their confidence channel (default ones); oracle_features
    (B or 1, num_frames, 768, VH, W) the real window's DINO features (model.dino_targets) for feedback="oracle";
    return_x0: also return the guided x0 estimates (float32) after the first call and at the last step.
    """
    if feedback not in FEEDBACK:
        raise ValueError(f"feedback={feedback!r}; expected one of {FEEDBACK}")
    if feedback == "oracle" and oracle_features is None:
        raise ValueError("feedback='oracle' needs oracle_features")
    pipe = model.pipeline
    unet, head, sched = model.unet, model.df_head, pipe.scheduler
    device = unet.device
    lo, hi = (float("-inf"), float("inf")) if band is None else (float(band[0]), float(band[1]))
    do_cfg = max_guidance_scale > 1.0
    n_branch = 2 if do_cfg else 1
    batch_size = action_hidden.shape[0]
    nh = history.shape[1]

    image_embeddings = action_hidden
    if do_cfg:
        image_embeddings = torch.cat([torch.zeros_like(image_embeddings), image_embeddings])
    image_latents = current_latent / pipe.vae.config.scaling_factor
    if do_cfg:
        image_latents = torch.cat([image_latents] * 2)
    image_latents = image_latents.to(image_embeddings.dtype).unsqueeze(1).repeat(1, num_frames + nh, 1, 1, 1)
    added_time_ids = pipe._get_add_time_ids(fps, motion_bucket_id, noise_aug_strength, image_embeddings.dtype,
                                            batch_size, 1, do_cfg).to(device)

    sched.set_timesteps(num_inference_steps, device=device)
    timesteps = sched.timesteps
    VH, W = current_latent.shape[-2:]
    latents = pipe.prepare_latents(batch_size, num_frames, unet.config.in_channels, VH * 8, W * 8,
                                   image_embeddings.dtype, device, generator, latents)

    guidance_scale = torch.linspace(min_guidance_scale, max_guidance_scale, num_frames).unsqueeze(0)
    guidance_scale = guidance_scale.to(device, latents.dtype).repeat(batch_size, 1)
    guidance_scale = _append_dims(guidance_scale, latents.ndim)
    history = torch.cat([history] * 2) if do_cfg else history

    F_all = nh + num_frames
    N = batch_size * n_branch
    D1 = model.df_channels
    hist_block = None
    if dino_history is not None and nh > 0:
        hf = ln_cells(dino_history.float().to(device))
        hc = (dino_history_conf.float().to(device).expand(hf.shape[0], -1, -1, -1, -1) if dino_history_conf is not None
              else torch.ones_like(hf[:, :, :1]))
        hist_block = torch.cat([hf, hc], 2)
    ctx = head_ctx(dino_history, N) if head is not None else None

    def _with_hist(b):
        if hist_block is not None:
            b = b.clone()
            b[:, :nh] = hist_block.to(b.dtype)
        return b

    def _block(est, s, dtype):
        """the DINO block from fed-back estimates est (None = zeros) and their confidence logits s (None = 1)"""
        if est is None:
            return _with_hist(torch.zeros(N, F_all, D1, VH, W, device=device, dtype=dtype))
        f = ln_cells(est.float())
        f = torch.cat([f, conf_feed(s) if s is not None else torch.ones_like(f[:, :, :1])], 2)
        return _with_hist(df_input(f, F_all, nh, dtype))

    oracle = None
    if feedback == "oracle":
        oracle = oracle_features.to(device)
        oracle = oracle.expand(N, *oracle.shape[1:]) if oracle.shape[0] == 1 else torch.cat([oracle] * n_branch)

    est = est_s = None                  # the previous step's estimate (both branches)
    fc = fc_s = None                    # the forecast
    fed = fed_s = None                  # the damped state
    out_fc = out_fc_s = None
    last = None
    sig = sched.sigmas
    x0s = {}

    def _keep_x0(i, noise_pred, latents):
        if return_x0 and i in (0, len(timesteps) - 1):
            s_ = float(sig[min(i, len(sig) - 1)])
            x0s[i] = (-s_ / (s_ ** 2 + 1) ** 0.5) * noise_pred[:, :, :4].float() + latents[:, :, :4].float() / (s_ ** 2 + 1)

    for i, t in enumerate(timesteps):
        lmi = torch.cat([latents] * n_branch) if n_branch > 1 else latents
        lmi = sched.scale_model_input(lmi, t)
        lmi = torch.cat([history, lmi], dim=1)
        lmi = torch.cat([lmi, image_latents], dim=2)
        image_embeddings = image_embeddings.to(unet.dtype)
        if head is None:                    # the video-only base model
            noise_pred = unet(lmi.to(unet.dtype), t, encoder_hidden_states=image_embeddings,
                              added_time_ids=added_time_ids, return_dict=False, frame_level_cond=True)[0]
            noise_pred = noise_pred[:, nh:]
            if do_cfg:
                u, c = noise_pred.chunk(2)
                noise_pred = u + guidance_scale * (c - u)
            _keep_x0(i, noise_pred, latents)
            latents = sched.step(noise_pred, t, latents).prev_sample
            continue
        sig_i = float(sig[min(i, len(sig) - 1)])
        off = feedback == "none" or sig_i > hi or sig_i < lo
        if off:
            blk = _block(None, None, lmi.dtype)
        elif feedback == "damped":
            blk = _block(fed, fed_s, lmi.dtype)
        elif feedback == "forecast":
            blk = _block(fc, fc_s, lmi.dtype)
        elif feedback == "oracle":
            blk = _block(oracle, None, lmi.dtype)
        else:
            blk = _block(est, est_s, lmi.dtype)
        lmi = torch.cat([lmi, blk], dim=2).to(unet.dtype)
        noise_pred, feats = unet(lmi, t, encoder_hidden_states=image_embeddings, added_time_ids=added_time_ids,
                                 return_dict=False, frame_level_cond=True, return_features=head.taps)
        est, est_s = pyr_readout(head, feats, F_all, nh, ctx=ctx)
        del feats
        last = est.chunk(n_branch)[1] if n_branch > 1 else est
        if fed is None:
            fed, fed_s = est.float(), est_s.float()
        else:
            sig_n = float(sig[min(i + 1, len(sig) - 1)])
            w = 1.0 - sig_n / sig_i if sig_i > 0 else 1.0
            fed = fed + w * (est.float() - fed)
            fed_s = fed_s + w * (est_s.float() - fed_s)
        if fc is None:
            fc, fc_s = est, est_s
            out_fc = est.chunk(n_branch)[1] if n_branch > 1 else est
            out_fc_s = est_s.chunk(n_branch)[1] if n_branch > 1 else est_s
        noise_pred = noise_pred[:, nh:]
        if do_cfg:
            u, c = noise_pred.chunk(2)
            noise_pred = u + guidance_scale * (c - u)
        _keep_x0(i, noise_pred, latents)
        latents = sched.step(noise_pred, t, latents).prev_sample
    x0_kw = dict(x0_first=x0s.get(0), x0_last=x0s.get(len(timesteps) - 1))
    if head is None:
        return SampleOut(latents=latents, forecast=None, forecast_conf=None, last_estimate=None, **x0_kw)
    return SampleOut(latents=latents, forecast=out_fc.detach(), forecast_conf=out_fc_s.detach(),
                     last_estimate=last.detach(), **x0_kw)


@torch.no_grad()
def encode_actions(model, action, texts):
    """(B, F, 7) normalized actions + B instructions -> (B, F, 1024) conditioning for the network."""
    return model.action_encoder(action, texts, model.tokenizer, model.text_encoder, True)
