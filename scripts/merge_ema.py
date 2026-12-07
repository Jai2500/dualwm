"""Assemble the per-rank EMA shards of a training checkpoint into one state dict (the weights that are evaluated).

Under FSDP each rank's ema_rank<r>.pt holds, for every trainable parameter in order, its flat shard on that rank
(possibly empty). Concatenating the shards over ranks gives the flat parameter. The parameter names and shapes come
from ema_keys.json (written by scripts/train.py) or, for older checkpoints, from the order of the matching keys in the
FSDP checkpoint's DCP metadata.

  python scripts/merge_ema.py --checkpoint_dir runs/dualwm/checkpoint-118000 --output runs/dualwm/dualwm_118k_ema.pt
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import torch

PREFIXES = ("model.unet.", "model.action_encoder.", "model.df_head.")


def keys_and_shapes(ckpt: Path):
    kf = ckpt / "ema_keys.json"
    if kf.exists():
        return [(k, tuple(s)) for k, s in json.loads(kf.read_text())]
    md_path = ckpt / "pytorch_model_fsdp_0" / ".metadata"
    with open(md_path, "rb") as f:
        md = pickle.load(f)
    keys = [k for k in md.state_dict_metadata if k.startswith(PREFIXES)]
    return [(k[len("model."):], tuple(md.state_dict_metadata[k].size)) for k in keys]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    ckpt = Path(a.checkpoint_dir)
    ks = keys_and_shapes(ckpt)
    files = sorted(ckpt.glob("ema_rank*.pt"), key=lambda q: int(q.stem.replace("ema_rank", "")))
    if not files:
        raise SystemExit(f"no ema_rank*.pt in {ckpt}")
    shards = [torch.load(f, map_location="cpu", weights_only=False)["ema_parameters"] for f in files]
    if any(len(s) != len(ks) for s in shards):
        raise SystemExit(f"{len(shards[0])} EMA entries per rank, {len(ks)} parameter names")
    out = {}
    for j, (k, shape) in enumerate(ks):
        flat = torch.cat([s[j].reshape(-1) for s in shards if s[j].numel() > 0])
        n = 1
        for d in shape:
            n *= d
        if flat.numel() != n:
            raise SystemExit(f"{k}: {flat.numel()} elements assembled, {n} expected {shape}")
        out[k] = flat.view(shape).contiguous()
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.output)
    print(f"[merge] {len(out)} tensors from {len(files)} ranks -> {a.output}")


if __name__ == "__main__":
    main()
