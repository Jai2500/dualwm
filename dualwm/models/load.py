"""Build DualWM and load a checkpoint: a merged EMA .pt from scripts/merge_ema.py, a .safetensors file, or a released
model by name ("3view" or "exterior"), downloaded from the Hugging Face Hub."""
from __future__ import annotations

import json
import os

import torch

from dualwm.config import DualWMConfig
from dualwm.models.world_model import DualWM


HUB_REPO = "jaibrdhn/DualWM"
HUB_MODELS = ("3view", "exterior")        # DualWM (three views) and DualWM (exterior only), 118k steps


def download_checkpoint(name: str = "3view", repo_id: str = HUB_REPO, revision: str | None = None,
                        cache_dir: str | None = None) -> str:
    """Local path of a released checkpoint, downloaded from the Hub on first use (huggingface_hub's cache). The file
    names are read from the repository's config.json."""
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(repo_id, "config.json", revision=revision, cache_dir=cache_dir)) as f:
        models = json.load(f)["checkpoints"]
    if name not in models:
        raise ValueError(f"unknown model {name!r}; {repo_id} has {sorted(models)}")
    return hf_hub_download(repo_id, models[name]["file"], revision=revision, cache_dir=cache_dir)


def resolve_checkpoint(ckpt: str | None) -> str | None:
    """A checkpoint path as given, or the downloaded file for a released model's name."""
    if ckpt is None or os.path.exists(str(ckpt)):
        return ckpt
    if str(ckpt) in HUB_MODELS:
        return download_checkpoint(str(ckpt))
    raise FileNotFoundError(f"{ckpt}: no such file, and not a released model ({', '.join(HUB_MODELS)})")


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
    them (a checkpoint without df_head.* keys is the video-only base model). ckpt_path: a file, or "3view" /
    "exterior" for the released models."""
    cfg = cfg or DualWMConfig()
    ckpt_path = resolve_checkpoint(ckpt_path)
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
