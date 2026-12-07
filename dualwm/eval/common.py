"""Shared pieces of the generation evaluation: the window draw, seeding, model and dataset setup, and decoding latents to
the uint8 frames every metric reads."""
from __future__ import annotations

import copy
import random

import numpy as np
import torch

VIEWS = ("ext1", "ext2", "wrist")
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def seed_all(s: int) -> None:
    s = int(s) % (2 ** 31 - 1)
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def draw_windows(n_total: int, n: int, seed: int = 42) -> list[int]:
    """The evaluation windows: a seeded draw of n indices into the val sample list (the same for every model)."""
    n = min(int(n), int(n_total))
    return torch.randperm(int(n_total), generator=torch.Generator().manual_seed(int(seed)))[:n].tolist()


def shard(indices: list[int], shard_idx: int, num_shards: int) -> list[tuple[int, int]]:
    """(window id, dataset index) pairs of one shard; the window id is the position in the draw."""
    return list(enumerate(indices))[int(shard_idx)::int(num_shards)]


def val_windows(cfg, num_frames: int):
    """The val split's windows with num_frames frames from the current frame on (frame step 1, sparse history, no history
    dropout): 5 for one chunk, 1 + 4 K for K chunks."""
    from dualwm.data.droid import DroidWindows
    c = copy.copy(cfg)
    c.num_frames = int(num_frames)
    c.view_select = None
    return DroidWindows(c, "val", his_dropout=False, sparse_history=True)


def window_at(ds, index: int) -> dict:
    s = ds.samples[int(index) % len(ds.samples)]
    return ds.window(s["episode_id"], s["frame_ids"][0], skip=1)


@torch.no_grad()
def decode_rgb_u8(model, latents: torch.Tensor, decode_chunk_size: int = 8) -> np.ndarray:
    """(B, F, 4, V*h, w) dataset-scale latents -> (V, B*F, H, W, 3) uint8 frames.

    Each view is decoded as its own clip (the way it was encoded), in chunks of decode_chunk_size frames, in the VAE's
    dtype; pixels are ((x + 1) / 2 * 255) truncated to uint8 after clamping to [-1, 1]."""
    vae = model.vae
    B, Fr, C, VH, W = latents.shape
    V = max(1, VH // model.view_h)
    h = VH // V
    tiles = latents.reshape(B, Fr, C, V, h, W).permute(0, 3, 1, 2, 4, 5).reshape(B * V, Fr, C, h, W)
    tiles = tiles / vae.config.scaling_factor
    clips = []
    for t in range(B * V):
        seq = []
        for i in range(0, Fr, decode_chunk_size):
            z = tiles[t, i:i + decode_chunk_size].to(dtype=vae.dtype)
            seq.append(vae.decode(z, num_frames=z.shape[0]).sample)
        clips.append(torch.cat(seq, dim=0))
    dec = torch.stack(clips).clamp(-1, 1)                                   # (B*V, F, 3, H, W)
    u8 = ((dec + 1) / 2 * 255).to(torch.uint8)
    Hi, Wi = u8.shape[-2:]
    return u8.view(B, V, Fr, 3, Hi, Wi).permute(1, 0, 2, 4, 5, 3).reshape(V, B * Fr, Hi, Wi, 3).cpu().numpy()


def build_eval_model(args, device, dtype):
    """The model for evaluation, from --ckpt_path and the config arguments."""
    from dualwm.config import config_from_args
    from dualwm.models.load import build_model
    cfg = config_from_args(args)
    model = build_model(args.ckpt_path, cfg, device=device, dtype=dtype)
    return model, cfg


def add_common_args(p):
    """Arguments shared by the generation-evaluation scripts (plus every DualWMConfig field)."""
    from dualwm.config import add_config_args
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--num_windows", type=int, default=256, help="windows of the seeded draw over the val split")
    p.add_argument("--eval_seed", type=int, default=42,
                   help="seed of the window draw and of the sampler noise (42: the paper's windows; 43: the held-out draw)")
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--dtype", default="bf16", choices=list(DTYPES))
    p.add_argument("--device", default="cuda")
    add_config_args(p)                     # includes --output_dir (required by the scripts)
    return p


def parse_eval_args(p):
    a = p.parse_args()
    if not a.output_dir:
        p.error("--output_dir is required")
    return a
