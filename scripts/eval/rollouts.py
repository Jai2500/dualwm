"""K-chunk rollouts (10 chunks = 8 s by default) of the evaluation windows, one rollout per window.

The model generates chunk after chunk, with its own generated frames as context and their DINO features (each frame
decoded alone) as DINO history, and the recorded actions. The generated frames and the autoencoded real frames are
dumped per window for scripts/eval/score_rollouts.py.

Sampler noise comes from the global random stream, seeded once with --eval_seed and consumed window after window in the
shard's order, so two models are noise-paired when they run the same windows with the same shard layout.

    python scripts/eval/rollouts.py --ckpt_path dualwm_118k.pt --packed_root DATA/droid_packed --meta_dir DATA/meta \
        --output_dir eval/dualwm/rollouts [--n_chunks 10] [--shard_idx i --num_shards n]

Writes dumps/sample_<window>.npz: pred_rgb, gt_rgb (V, 1 + 4K, H, W, 3) uint8 (frame 0 = the real current frame),
episode_id, frame_ids, text.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dualwm.eval.common import (DTYPES, parse_eval_args, add_common_args, build_eval_model, decode_rgb_u8, draw_windows, shard,  # noqa: E402
                                val_windows, window_at)
from dualwm.eval.generate import CHUNK, STRIDE, rollout                                                     # noqa: E402


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--n_chunks", type=int, default=10)
    p.add_argument("--save_latents", action="store_true", help="also store the predicted and real latents")
    a = parse_eval_args(p)
    torch.manual_seed(a.eval_seed); np.random.seed(a.eval_seed); random.seed(a.eval_seed)
    dev, dtype = torch.device(a.device), DTYPES[a.dtype]
    model, cfg = build_eval_model(a, dev, dtype)
    ds = val_windows(cfg, (int(a.n_chunks) - 1) * STRIDE + CHUNK)
    idxs = draw_windows(len(ds), a.num_windows, a.eval_seed)
    out = os.path.join(a.output_dir, "dumps")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(a.output_dir, f"config_shard{a.shard_idx}of{a.num_shards}.json"), "w") as f:
        json.dump({**vars(a), "band": cfg.band, "feedback": cfg.feedback}, f, indent=1, default=str)
    for sample_id, idx in shard(idxs, a.shard_idx, a.num_shards):
        t0 = time.time()
        w = window_at(ds, idx)
        pred, real = rollout(model, w, a.n_chunks, feedback=cfg.feedback, band=cfg.band, steps=cfg.num_inference_steps,
                             guidance=(cfg.min_guidance_scale, cfg.max_guidance_scale), device=dev, dtype=dtype)
        extra = dict(pred_latent=pred[0].half().cpu().numpy(), gt_latent=real[0].half().cpu().numpy()) \
            if a.save_latents else {}
        np.savez_compressed(os.path.join(out, f"sample_{sample_id:04d}.npz"), pred_rgb=decode_rgb_u8(model, pred),
                            gt_rgb=decode_rgb_u8(model, real), episode_id=int(w["episode_id"]),
                            frame_ids=np.asarray(w["frame_ids"], np.int32), num_history=int(model.num_history),
                            chunk0_len=CHUNK, stride=STRIDE, text=str(w["text"]), **extra)
        print(f"[rollouts] window {sample_id} (episode {w['episode_id']}): {pred.shape[1]} frames, "
              f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
