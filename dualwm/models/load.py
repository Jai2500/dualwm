"""Build DualWM and load a checkpoint (a merged EMA .pt from scripts/merge_ema.py, or a released checkpoint)."""
from __future__ import annotations

import torch

from dualwm.config import DualWMConfig
from dualwm.models.world_model import DualWM


def load_state_dict(path: str) -> dict:
    """A checkpoint as a flat state dict: a .safetensors file (the released checkpoints) or a torch .pt file."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(path))
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd and not any(k.startswith("unet.") for k in sd):
        sd = sd["state_dict"]
    return {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}


def pad_conv_in(model, state_dict: dict) -> dict:
    """Zero-pad a narrower conv_in weight (the base model's 8 input channels) to the model's (777 with the DINO block),
    so a base checkpoint warm-starts DualWM exactly at the base model. load_state_dict raises on a shape mismatch even
    with strict=False."""
    tgt = model.unet.conv_in.weight
    w = state_dict.get("unet.conv_in.weight")
    if w is not None and w.shape[1] < tgt.shape[1]:
        pad = torch.zeros(w.shape[0], tgt.shape[1] - w.shape[1], *w.shape[2:], dtype=w.dtype)
        state_dict["unet.conv_in.weight"] = torch.cat([w, pad], dim=1)
    return state_dict


def build_model(ckpt_path: str | None, cfg: DualWMConfig | None = None, device="cuda", dtype=torch.bfloat16,
                eval_mode: bool = True) -> DualWM:
    """The model with the checkpoint's weights. The DINO head and its copy gate are built when the checkpoint has
    them (a checkpoint without df_head.* keys is the video-only base model)."""
    cfg = cfg or DualWMConfig()
    sd = load_state_dict(ckpt_path) if ckpt_path else None
    if sd is not None:
        cfg.dino_head = any(k.startswith("df_head.") for k in sd)
        has_gate = "df_head.gate.weight" in sd
        if has_gate and cfg.gate_views is None:
            cfg.gate_views = (0, 1)           # the per-view gate biases come from the checkpoint
        elif not has_gate:
            cfg.gate_views = None
    model = DualWM(cfg)
    if sd is not None:
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad = [k for k in missing if k.startswith(("unet.", "action_encoder.", "df_head."))]
        if bad or unexpected:
            raise RuntimeError(f"checkpoint {ckpt_path}: missing {bad[:5]} ({len(bad)}), unexpected {unexpected[:5]} "
                               f"({len(unexpected)})")
    model = model.to(device=device, dtype=dtype)
    if eval_mode:
        model.eval()
        model.pipeline.set_progress_bar_config(disable=True)
    return model
