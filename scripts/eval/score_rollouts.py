"""Score rollout dumps (scripts/eval/rollouts.py): per-frame metrics and the features FID and FVD are computed from.

Per window, view and generated frame (frame 0, the real current frame, is excluded), against the autoencoded real frame:
PSNR, SSIM, LPIPS, DISTS. Features: Inception-v3 pool features of every generated and real frame (FID), and I3D features
of the 16-frame clips of frames 1-16 and 25-40 (FVD).

    python scripts/eval/score_rollouts.py --dumps eval/dualwm/rollouts --out eval/dualwm/rollout_scores \
        --i3d_weights i3d_torchscript.pt [--inception_weights pt_inception-2015-12-05-6726825d.pth] \
        [--shard_idx i --num_shards n]

Writes shards/rows_<i>.csv and shards/feats_<i>.npz; scripts/eval/report.py rollouts summarizes them.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dualwm.eval.common import VIEWS                                                         # noqa: E402
from dualwm.eval.metrics import FVD_CLIPS, FrameMetrics, I3DFeatures, InceptionFeatures, chunk_of  # noqa: E402


def find_dumps(d):
    out = {}
    for f in glob.glob(os.path.join(d, "**", "sample_*.npz"), recursive=True):
        m = re.match(r"sample_(\d+)\.npz$", os.path.basename(f))
        if m:
            out[int(m.group(1))] = f
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--i3d_weights", required=True, help="StyleGAN-V's i3d_torchscript.pt")
    ap.add_argument("--inception_weights", default=None, help="torch-fidelity's Inception weights (downloaded if unset)")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import pandas as pd
    dev = torch.device(a.device)
    fm = FrameMetrics(dev)
    inc = InceptionFeatures(dev, a.inception_weights)
    i3d = I3DFeatures(dev, a.i3d_weights)
    dumps = find_dumps(a.dumps)
    sids = sorted(dumps)[a.shard_idx::a.num_shards]
    os.makedirs(os.path.join(a.out, "shards"), exist_ok=True)
    print(f"[score] {len(dumps)} dumps; shard {a.shard_idx}/{a.num_shards}: {len(sids)} windows", flush=True)
    rows, ids, eps = [], [], []
    feats = {k: [] for k in ("inc_g", "inc_r", "i3d_g", "i3d_r")}
    nfr = None
    for n, sid in enumerate(sids):
        t0 = time.time()
        Z = np.load(dumps[sid])
        P, G = Z["pred_rgb"], Z["gt_rgb"]                                    # (V, F, H, W, 3) uint8
        V, Fn = P.shape[:2]
        nfr = nfr or Fn
        if Fn != nfr:
            print(f"[score] skip window {sid}: {Fn} frames, expected {nfr}", flush=True)
            continue
        T = Fn - 1
        m = fm.per_frame(P[:, 1:], G[:, 1:])
        p = torch.from_numpy(P[:, 1:]).to(dev).permute(0, 1, 4, 2, 3)
        g = torch.from_numpy(G[:, 1:]).to(dev).permute(0, 1, 4, 2, 3)
        ig = inc(p.flatten(0, 1)).view(V, T, -1)
        ir = inc(g.flatten(0, 1)).view(V, T, -1)
        for vi in range(V):
            for t in range(T):
                f = t + 1
                rows.append(dict(sample=sid, episode=int(Z["episode_id"]), view=VIEWS[vi], frame=f, chunk=chunk_of(f),
                                 **{k: float(m[k][vi, t]) for k in ("psnr", "ssim", "lpips", "dists")}))
        cg = [P[:, s0:s1] for s0, s1 in FVD_CLIPS.values() if s1 <= Fn]
        cr = [G[:, s0:s1] for s0, s1 in FVD_CLIPS.values() if s1 <= Fn]
        if cg:
            cg, cr = np.stack(cg, 1), np.stack(cr, 1)                        # (V, S, 16, H, W, 3)
            feats["i3d_g"].append(i3d(cg.reshape(-1, *cg.shape[2:])).reshape(V, cg.shape[1], -1).astype(np.float32))
            feats["i3d_r"].append(i3d(cr.reshape(-1, *cr.shape[2:])).reshape(V, cr.shape[1], -1).astype(np.float32))
        feats["inc_g"].append(ig.half().cpu().numpy())
        feats["inc_r"].append(ir.half().cpu().numpy())
        ids.append(sid)
        eps.append(int(Z["episode_id"]))
        print(f"[score] {n + 1}/{len(sids)} window {sid}: {Fn} frames, {time.time() - t0:.0f} s", flush=True)
        if (n + 1) % 8 == 0 or n + 1 == len(sids):
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "shards", f"rows_{a.shard_idx:02d}.csv"), index=False)
            np.savez(os.path.join(a.out, "shards", f"feats_{a.shard_idx:02d}.npz"), ids=np.asarray(ids),
                     episodes=np.asarray(eps), **{k: np.stack(v) for k, v in feats.items() if v})
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump({**vars(a), "fvd_clips": FVD_CLIPS}, f, indent=1)


if __name__ == "__main__":
    main()
