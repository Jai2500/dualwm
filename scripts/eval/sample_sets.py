"""One-chunk sample sets: N samples per evaluation window, scored against the autoencoded real frames.

For each window of the seeded draw over the val split, the model generates the chunk (frames 1-4 after the given current
frame) N times from the real context, each sample with its own seed keyed to the window and the sample index, so the
sampler noise is paired across models. Per view, averaged over the samples:
  psnr    10 log10(1 / MSE), the MSE over the chunk's four frames (pixels in [0, 1])
  lpips   AlexNet LPIPS, its spatial map averaged over the chunk
  ssim    SSIM per frame (uint8), averaged
  dists   DISTS per frame, averaged
  sharp   |log| of the ratio of the frame's Laplacian variance to the real frame's, averaged

    python scripts/eval/sample_sets.py --ckpt_path dualwm_118k.pt --packed_root DATA/droid_packed --meta_dir DATA/meta \
        --output_dir eval/dualwm/sets [--feedback damped --band 1,20] [--shard_idx i --num_shards n]

Writes rows_shard<i>of<n>.jsonl (one row per window) and config.json; scripts/eval/report.py sets summarizes them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dualwm.eval.common import (DTYPES, parse_eval_args, VIEWS, add_common_args, build_eval_model, decode_rgb_u8, draw_windows,  # noqa: E402
                                seed_all, shard, val_windows, window_at)
from dualwm.eval.generate import CHUNK, sample_one_chunk                                                    # noqa: E402
from dualwm.eval.metrics import FrameMetrics, lapvar, ssim_u8                                                # noqa: E402


def score_set(fm: FrameMetrics, preds_u8, real_u8, dev):
    """preds_u8 (N, V, T, H, W, 3), real_u8 (V, T, H, W, 3) uint8 -> {metric_view: value}."""
    P = torch.from_numpy(preds_u8).to(dev).permute(0, 1, 2, 5, 3, 4).float() / 255         # (N, V, T, 3, H, W)
    Y = torch.from_numpy(np.ascontiguousarray(real_u8)).to(dev).permute(0, 1, 4, 2, 3).float() / 255
    N, V, T, _, H, W = P.shape
    with torch.no_grad():
        mse = ((P - Y[None]) ** 2).mean(3)                                                  # (N, V, T, H, W)
        lpm = torch.stack([fm.lpips_map(P[j].flatten(0, 1) * 2 - 1, Y.flatten(0, 1) * 2 - 1)[:, 0].view(V, T, H, W)
                           for j in range(N)])
        dists = torch.stack([fm.dists(P[j].flatten(0, 1).clamp(0, 1), Y.flatten(0, 1).clamp(0, 1)).view(V, T)
                             for j in range(N)])
        sh = (lapvar(P.flatten(0, 2)).view(N, V, T).clamp_min(1e-8).log()
              - lapvar(Y.flatten(0, 1)).view(V, T).clamp_min(1e-8).log()).abs()
    pu = (P * 255).round().byte().permute(0, 1, 2, 4, 5, 3).cpu().numpy()
    yu = (Y * 255).round().byte().permute(0, 1, 3, 4, 2).cpu().numpy()
    full = torch.ones(T, H, W, dtype=torch.bool, device=dev)          # the whole view

    def region_mean(x, m=full):
        return float((x * m).sum() / m.sum())

    row = {}
    for vi, v in enumerate(VIEWS[:V]):
        per = [region_mean(mse[j, vi]) for j in range(N)]
        row[f"psnr_{v}"] = float(np.mean([10 * np.log10(1.0 / max(x, 1e-10)) for x in per]))
        row[f"lpips_{v}"] = float(np.mean([region_mean(lpm[j, vi]) for j in range(N)]))
        row[f"ssim_{v}"] = float(np.mean([[ssim_u8(yu[vi, t], pu[j, vi, t]) for t in range(T)] for j in range(N)]))
        row[f"dists_{v}"] = float(dists[:, vi].mean())
        row[f"sharp_{v}"] = float(sh[:, vi].mean())
    return row


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--save_frames", action="store_true", help="also store the uint8 frames of every window")
    a = parse_eval_args(p)
    dev, dtype = torch.device(a.device), DTYPES[a.dtype]
    seed_all(a.eval_seed)
    model, cfg = build_eval_model(a, dev, dtype)
    ds = val_windows(cfg, CHUNK)
    idxs = draw_windows(len(ds), a.num_windows, a.eval_seed)
    fm = FrameMetrics(dev)
    os.makedirs(a.output_dir, exist_ok=True)
    tag = f"shard{a.shard_idx}of{a.num_shards}"
    with open(os.path.join(a.output_dir, "config.json"), "w") as f:
        json.dump({**vars(a), "band": cfg.band, "feedback": cfg.feedback}, f, indent=1, default=str)
    nh, N = model.num_history, int(a.n_samples)
    rows = []
    out_rows = os.path.join(a.output_dir, f"rows_{tag}.jsonl")
    for sample_id, idx in shard(idxs, a.shard_idx, a.num_shards):
        t0 = time.time()
        seed_all(a.eval_seed * 7919 + sample_id)
        w = window_at(ds, idx)
        dh = model.dino_history(w["latent"][None, :nh].to(dev, dtype)) if model.df_head is not None else None
        preds, real = [], None
        for j in range(N):
            seed_all(a.eval_seed * 1_000_003 + sample_id * 9_973 + j * 101 + 17)
            plat, glat = sample_one_chunk(model, w, feedback=cfg.feedback, band=cfg.band, steps=cfg.num_inference_steps,
                                          guidance=(cfg.min_guidance_scale, cfg.max_guidance_scale), dino_history=dh,
                                          device=dev, dtype=dtype)
            preds.append(decode_rgb_u8(model, plat)[:, 1:])
            if real is None:
                real = decode_rgb_u8(model, glat)
        row = {"sample_id": sample_id, "dataset_index": int(idx), "episode_id": int(w["episode_id"]), "n_samples": N,
               **score_set(fm, np.stack(preds), real[:, 1:], dev)}
        rows.append(row)
        if a.save_frames:
            np.savez_compressed(os.path.join(a.output_dir, f"frames_w{sample_id:04d}.npz"), pred=np.stack(preds),
                                real=real[:, 1:], current=real[:, 0])
        with open(out_rows + ".tmp", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        os.replace(out_rows + ".tmp", out_rows)
        print(f"[sets] window {sample_id}: psnr ext1 {row['psnr_ext1']:.2f} wrist {row['psnr_wrist']:.2f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    print(f"[sets] shard done: {len(rows)} windows -> {out_rows}", flush=True)


if __name__ == "__main__":
    main()
