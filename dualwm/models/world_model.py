"""DualWM: an action-conditioned video world model (Ctrl-World on SVD) whose network also predicts the DINOv2 features of
the frames it generates.

One network call F(x_sigma; sigma, c, f, a) returns the denoiser's estimate x0 and the DINO head's estimate z with its
confidence. The fed-back input f (768 DINO channels + 1 confidence channel per cell, zero-initialized in conv_in)
carries the head's own estimate during sampling. The context c = (c_pix, c_dino) holds the six history frames' latents
and, in the same DINO channels, their real DINO features (the DINO history).

Every conv_in input frame is [noisy latent 4 | current-frame latent 4 | DINO 768 | confidence 1] = 777 channels.

Training (forward()): two passes on the same noisy input. Pass 1 (no gradient, zero fed-back input) gives the estimate
z~; pass 2 takes LayerNorm(z~) and its confidence as input (the real features for df_true_prob of the samples, zeros
for df_drop_prob of them) and computes the EDM loss plus df_weight x the confidence-weighted cosine loss. The DINO
history is dropped for df_hist_drop_prob of the samples, and pixel-context dropout zeroes the history latents and the
current-frame latent for pix_drop_prob of the others.

With dino_head=False (config) the model is the video-only base model ("Base" in the paper): no DINO channels, no head,
the EDM loss alone.

The module names (unet, action_encoder, df_head, vae, image_encoder, text_encoder) match the released checkpoints.
"""
from __future__ import annotations

import einops
import torch
import torch.nn as nn

from dualwm.models.dino_head import (DINO_DIM, DINO_PATCH, DinoPyramidHead, DinoTeacher, conf_cos_loss, conf_feed,
                                     df_input, ln_cells, pyr_readout)
from dualwm.models.pipeline_stable_video_diffusion import StableVideoDiffusionPipeline
from dualwm.models.unet_spatio_temporal_condition import UNetSpatioTemporalConditionModel

P_MEAN, P_STD = 0.7, 1.6            # training noise levels: ln sigma ~ N(0.7, 1.6^2)
CFG_DROP = 0.05                     # actions and text dropped together for classifier-free guidance


def _rank_key():
    """An offset for the keyed per-sample draws (pixel dropout, DINO input draws, DINO-history drop), so each rank draws
    its own samples; 0 on rank 0 and without torch.distributed."""
    import torch.distributed as dist
    r = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    return int(r) * 7_919_000_029


class Action_encoder2(nn.Module):
    """Ctrl-World's action encoder: an MLP on each frame's 7-d action (normalized absolute end-effector pose and gripper),
    plus the CLIP text embedding of the instruction."""

    def __init__(self, action_dim, action_num, hidden_size, text_cond=True):
        super().__init__()
        self.action_dim = action_dim
        self.action_num = action_num
        self.hidden_size = hidden_size
        self.text_cond = text_cond
        self.action_encode = nn.Sequential(
            nn.Linear(int(action_dim), 1024), nn.SiLU(),
            nn.Linear(1024, 1024), nn.SiLU(),
            nn.Linear(1024, 1024),
        )
        nn.init.kaiming_normal_(self.action_encode[0].weight, mode="fan_in", nonlinearity="relu")
        nn.init.kaiming_normal_(self.action_encode[2].weight, mode="fan_in", nonlinearity="relu")

    def forward(self, action, texts=None, text_tokinizer=None, text_encoder=None, frame_level_cond=True):
        """action (B, T, 7) -> (B, T, 1024)."""
        if not frame_level_cond:
            action = einops.rearrange(action, "b t d -> b 1 (t d)")
        action = self.action_encode(action)
        if texts is not None and self.text_cond:
            with torch.no_grad():
                inputs = text_tokinizer(texts, padding="max_length", return_tensors="pt",
                                        truncation=True).to(text_encoder.device)
                hidden_text = text_encoder(**inputs).text_embeds                         # (B, 512)
                hidden_text = einops.repeat(hidden_text, "b c -> b 1 (n c)", n=2)       # (B, 1, 1024)
            action = action + hidden_text
        return action


def widen_conv_in(unet, extra: int) -> None:
    """Replace unet.conv_in by one taking `extra` more input channels; new weights zero, old ones copied."""
    old = unet.conv_in
    with torch.random.fork_rng(devices=[]):
        new = nn.Conv2d(old.in_channels + extra, old.out_channels, old.kernel_size, old.stride, old.padding)
    with torch.no_grad():
        new.weight.zero_(); new.weight[:, : old.in_channels] = old.weight; new.bias.copy_(old.bias)
    unet.conv_in = new.to(old.weight.device, old.weight.dtype)


class DualWM(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.num_history = int(args.num_history)
        from diffusers.utils import logging as _dlog
        _v = _dlog.get_verbosity()
        _dlog.set_verbosity_error()          # the pipeline is loaded with diffusers' UNet, replaced just below
        try:
            self.pipeline = StableVideoDiffusionPipeline.from_pretrained(args.svd_path)
        finally:
            _dlog.set_verbosity(_v)
        unet = UNetSpatioTemporalConditionModel()
        unet.load_state_dict(self.pipeline.unet.state_dict(), strict=False)
        self.pipeline.unet = unet
        self.unet = self.pipeline.unet

        # The DINO block of conv_in (768 features + 1 confidence), zero-initialized, so training starts exactly at the
        # base model; the head is built under fork_rng, so the global random stream is that of the base model.
        self.view_h = int(args.height) // 8                     # latent rows per camera view
        self.df_dim = DINO_DIM
        self.df_channels = 0
        self.df_head = None
        if getattr(args, "dino_head", True):
            self.df_channels = DINO_DIM + 1
            widen_conv_in(self.unet, self.df_channels)
            gv = getattr(args, "gate_views", None)
            with torch.random.fork_rng(devices=[]):
                self.df_head = DinoPyramidHead(view_h=self.view_h, gate_views=gv)
        self._teachers = {}
        self._df_calls = 0
        self._pix_calls = 0

        self.vae = self.pipeline.vae
        self.image_encoder = self.pipeline.image_encoder
        self.scheduler = self.pipeline.scheduler
        self.vae.requires_grad_(False)
        self.image_encoder.requires_grad_(False)
        self.unet.requires_grad_(True)
        if getattr(args, "gradient_checkpointing", True):
            self.unet.enable_gradient_checkpointing()

        from transformers import AutoTokenizer, CLIPTextModelWithProjection
        self.text_encoder = CLIPTextModelWithProjection.from_pretrained(args.clip_path)
        self.tokenizer = AutoTokenizer.from_pretrained(args.clip_path, use_fast=False)
        self.text_encoder.requires_grad_(False)
        self.action_encoder = Action_encoder2(action_dim=args.action_dim,
                                              action_num=int(self.num_history + args.num_frames),
                                              hidden_size=1024, text_cond=args.text_cond)

    # ------------------------------------------------------------------------------------------------ DINO targets
    def teacher(self, h: int, w: int, device):
        """The frozen DINOv2 teacher for a view of h x w latent cells (one per view shape, built on first use)."""
        key = (int(h), int(w))
        if key not in self._teachers:
            self._teachers[key] = DinoTeacher(device, hw=(DINO_PATCH * key[0], DINO_PATCH * key[1]))
        return self._teachers[key]

    def decode_views(self, latents):
        """(B, T, 4, V*h, w) latents (dataset scale) -> (B, V, T, 3, 8h, 8w) RGB in [0, 1]; each view is decoded as its
        own T-frame clip (the way it was encoded)."""
        B, T, C, VH, W = latents.shape
        V = max(1, VH // self.view_h)
        h = VH // V
        tiles = latents[:, :, :4].reshape(B, T, 4, V, h, W).permute(0, 3, 1, 2, 4, 5).reshape(B * V, T, 4, h, W)
        tiles = tiles / self.vae.config.scaling_factor
        out = [self.vae.decode(tiles[i].to(self.vae.dtype), num_frames=T).sample for i in range(B * V)]
        rgb = torch.stack(out).float().clamp(-1, 1).add(1).div(2)                         # (B*V, T, 3, H, W)
        return rgb.view(B, V, T, *rgb.shape[2:])

    def dino_targets(self, latents):
        """DINO features of the decoded window frames: (B, T, 4, VH, W) -> (B, T, 768, VH, W). No grad; fork_rng."""
        dev = latents.device
        with torch.no_grad(), torch.random.fork_rng(devices=[dev]):
            rgb = self.decode_views(latents)                                             # (B, V, T, 3, H, W)
            B, V, T = rgb.shape[:3]
            h, w = latents.shape[-2] // V, latents.shape[-1]
            f = self.teacher(h, w, dev)(rgb.flatten(0, 2))                               # (B*V*T, D, h, w)
            f = f.view(B, V, T, *f.shape[1:]).permute(0, 2, 3, 1, 4, 5)                  # (B, T, D, V, h, w)
            return f.reshape(B, T, f.shape[2], V * h, w)

    def dino_history(self, hist_lat):
        """The DINO history: features of each history frame decoded alone (one batched VAE call, num_frames=1), so a
        frame's features do not depend on its neighbours. (B, H, 4, VH, W) -> (B, H, 768, VH, W). No grad; fork_rng."""
        dev = hist_lat.device
        B, H, _, VH, W = hist_lat.shape
        V = max(1, VH // self.view_h)
        h = VH // V
        with torch.no_grad(), torch.random.fork_rng(devices=[dev]):
            t = hist_lat[:, :, :4].reshape(B, H, 4, V, h, W).permute(0, 1, 3, 2, 4, 5).reshape(B * H * V, 4, h, W)
            t = t / self.vae.config.scaling_factor
            rgb = self.vae.decode(t.to(self.vae.dtype), num_frames=1).sample.float().clamp(-1, 1).add(1).div(2)
            f = self.teacher(h, W, dev)(rgb).float()                                     # (B*H*V, D, h, W)
        D = f.shape[1]
        return f.view(B, H, V, D, h, W).permute(0, 1, 3, 2, 4, 5).reshape(B, H, D, V * h, W)

    # ------------------------------------------------------------------------------------------------ training
    def _keyed_rand(self, salt: int, counter: int, shape, device):
        g = torch.Generator(device=device)
        g.manual_seed(int(getattr(self.args, "seed", 0) or 0) * 1_000_003 + salt + counter + _rank_key())
        return torch.rand(*shape, generator=g, device=device)

    def _pix_drop_mask(self, B, device):
        """Pixel-context dropout: (B,) bool, True = this sample's history latents and current-frame latent are zero.
        A keyed draw (no global-RNG draws)."""
        p = float(getattr(self.args, "pix_drop_prob", 0.0) or 0.0)
        if p <= 0:
            return None
        m = self._keyed_rand(91_019, self._pix_calls, (B,), device) < p
        self._pix_calls += 1
        return m

    def _df_pass1(self, latents, input_latents, nh, c_noise, action_hidden, added_time_ids, pix_drop):
        """Pass 1 and the DINO block of pass 2. -> (input_latents with the DINO block, targets, newest history frame's
        raw DINO features for the copy gate)."""
        F_all = input_latents.shape[1]
        dev = latents.device
        tgt = self.dino_targets(latents[:, nh:])                                         # (B, T, 768, VH, W)
        zero = torch.zeros(*input_latents.shape[:2], self.df_channels, *input_latents.shape[3:],
                           device=dev, dtype=input_latents.dtype)
        # DINO history: the history frames' real features (confidence 1), dropped (zeros, confidence 0) for
        # df_hist_drop_prob of the samples that keep their pixel context
        raw = self.dino_history(latents[:, :nh])
        hist = ln_cells(raw)
        ctx = raw[:, -1].float()
        del raw
        uh = self._keyed_rand(77_017, self._df_calls, (3, hist.shape[0]), dev)[2]
        p_hd = float(getattr(self.args, "df_hist_drop_prob", 0.15))
        if self.training and p_hd > 0:
            hd = uh < p_hd
            if pix_drop is not None:
                hd = hd & ~pix_drop
            hist = torch.where(hd.view(-1, 1, 1, 1, 1), torch.zeros_like(hist), hist)
            ctx = torch.where(hd.view(-1, 1, 1, 1), torch.zeros_like(ctx), ctx)
            q = (~hd).to(hist.dtype).view(-1, 1, 1, 1, 1).expand(*hist.shape[:2], 1, *hist.shape[3:])
            hist = torch.cat([hist, q], 2)
        else:
            hist = torch.cat([hist, torch.ones_like(hist[:, :, :1])], 2)
        zero = zero.clone()
        zero[:, :nh] = hist.to(zero.dtype)
        with torch.no_grad():
            _o = self.unet(torch.cat([input_latents, zero], 2), c_noise, encoder_hidden_states=action_hidden,
                           added_time_ids=added_time_ids, frame_level_cond=True, return_features=self.df_head.taps)
            sc, s1 = pyr_readout(self.df_head, _o[1], F_all, nh, ctx=ctx)
            sc, s1 = sc.float(), s1.float()
        del _o
        torch.clear_autocast_cache()            # bf16 weight casts made under no_grad must not reach pass 2
        B = sc.shape[0]
        u = self._keyed_rand(77_017, self._df_calls, (2, B), dev)
        self._df_calls += 1
        cf = conf_feed(s1)
        p_true = float(getattr(self.args, "df_true_prob", 0.05))
        if self.training and p_true > 0:        # the real features (confidence 1)
            rep = (u[0] < p_true).view(B, 1, 1, 1, 1)
            sc = torch.where(rep, tgt.float(), sc)
            cf = torch.where(rep, torch.ones_like(cf), cf)
        sc = ln_cells(sc)
        p_drop = float(getattr(self.args, "df_drop_prob", 0.1))
        if self.training and p_drop > 0:        # zeros (confidence 0)
            dd = (u[1] < p_drop).view(B, 1, 1, 1, 1)
            sc = torch.where(dd, torch.zeros_like(sc), sc)
            cf = torch.where(dd, torch.zeros_like(cf), cf)
        blk = df_input(torch.cat([sc, cf], 2), F_all, nh, input_latents.dtype)
        blk[:, :nh] = hist.to(blk.dtype)
        return torch.cat([input_latents, blk], 2), tgt, ctx

    def forward(self, batch):
        """batch: latent (B, nh + T, 4, VH, W) in dataset scale, action (B, nh + T, 7), text (B strings).
        -> (loss, dict of scalar logs)."""
        latents = batch["latent"]
        texts = batch["text"]
        device = self.unet.device
        nh = self.num_history
        latents = latents.to(device)
        bsz, num_frames = latents.shape[:2]

        # the current frame is the image condition (noised by sigma in [0, 0.2]), on every frame's channels
        current_img = latents[:, nh]
        sigma = torch.rand([bsz, 1, 1, 1], device=device) * 0.2
        c_in = 1 / (sigma**2 + 1) ** 0.5
        current_img = c_in * (current_img + torch.randn_like(current_img) * sigma)
        condition_latent = einops.repeat(current_img, "b c h w -> b f c h w", f=num_frames)

        action_hidden = self.action_encoder(batch["action"].to(device), texts, self.tokenizer, self.text_encoder,
                                            frame_level_cond=True)
        text_mask = (torch.rand(bsz, device=device) > CFG_DROP).unsqueeze(1).unsqueeze(2)
        action_hidden = action_hidden * text_mask + torch.zeros_like(action_hidden) * (~text_mask)

        # EDM forward process on the window frames (SVD preconditioning, sigma_data = 1)
        sigma = (torch.randn([bsz, 1, 1, 1, 1], device=device) * P_STD + P_MEAN).exp()
        c_skip = 1 / (sigma**2 + 1)
        c_out = -sigma / (sigma**2 + 1) ** 0.5
        c_in = 1 / (sigma**2 + 1) ** 0.5
        c_noise = (sigma.log() / 4).reshape([bsz])
        loss_weight = (sigma**2 + 1) / sigma**2
        noisy_latents = latents + torch.randn_like(latents) * sigma

        # history latents with a little noise (std up to 0.3)
        sigma_h = torch.randn([bsz, nh, 1, 1, 1], device=device) * 0.3
        history = latents[:, :nh]
        noisy_history = 1 / (sigma_h**2 + 1) ** 0.5 * (history + sigma_h * torch.randn_like(history))

        has_head = self.df_head is not None
        pix_drop = self._pix_drop_mask(bsz, device) if (self.training and has_head) else None
        if pix_drop is not None:
            _pd = pix_drop.view(-1, 1, 1, 1, 1)
            noisy_history = torch.where(_pd, torch.zeros_like(noisy_history), noisy_history)
            condition_latent = torch.where(_pd, torch.zeros_like(condition_latent), condition_latent)
        input_latents = torch.cat([noisy_history, c_in * noisy_latents[:, nh:]], dim=1)
        input_latents = torch.cat([input_latents, condition_latent / self.vae.config.scaling_factor], dim=2)
        added_time_ids = self.pipeline._get_add_time_ids(self.args.fps, self.args.motion_bucket_id, 0.0,
                                                         action_hidden.dtype, bsz, 1, False).to(device)

        if not has_head:                     # Base: the EDM loss alone
            model_pred = self.unet(input_latents, c_noise, encoder_hidden_states=action_hidden,
                                   added_time_ids=added_time_ids, frame_level_cond=True).sample
            predict_x0 = c_out * model_pred + c_skip * noisy_latents
            loss = ((predict_x0[:, nh:] - latents[:, nh:]) ** 2 * loss_weight).mean()
            return loss, {"loss_edm": loss.detach()}

        input_latents, df_tgt, ctx = self._df_pass1(latents, input_latents, nh, c_noise, action_hidden, added_time_ids,
                                                    pix_drop)
        model_pred, feats = self.unet(input_latents, c_noise, encoder_hidden_states=action_hidden,
                                      added_time_ids=added_time_ids, frame_level_cond=True,
                                      return_features=self.df_head.taps)
        df_pred, df_s = pyr_readout(self.df_head, {t: feats.pop(t) for t in self.df_head.taps},
                                    input_latents.shape[1], nh, ctx=ctx)
        del feats
        predict_x0 = c_out * model_pred + c_skip * noisy_latents

        se = (predict_x0[:, nh:] - latents[:, nh:]) ** 2 * loss_weight
        dw = float(getattr(self.args, "diff_weight", 1.0))       # 0: the predictor-only control
        loss_edm = se.mean()
        loss = loss_edm if dw == 1.0 else dw * loss_edm
        loss_df, df_cos, df_kappa = conf_cos_loss(df_pred, df_tgt, df_s, float(getattr(self.args, "df_conf_alpha", 1.0)))
        loss = loss + float(getattr(self.args, "df_weight", 0.05)) * loss_df
        logs = {"loss_edm": loss_edm.detach(), "loss_df": loss_df.detach(), "df_cos": df_cos, "df_kappa": df_kappa}
        if pix_drop is not None:
            logs["pix_drop_frac"] = pix_drop.float().mean()
        if self.df_head.gate_stats is not None:
            for v in range(int(self.df_head.gate_stats.numel())):
                logs[f"df_gate_v{v}"] = self.df_head.gate_stats[v]
        return loss, logs
