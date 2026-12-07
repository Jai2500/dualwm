"""The DINO forecast in video rollouts: how close each DINO-space prediction is to the real future (supplement, the
forecast table and its paired intervals).

Windows: a seeded draw (seed 42) from the held-out windows, the same draw for every model. Each window is rolled out
for --chunks chunks with the video sampler (50 Euler steps, guidance 1 -> 2 over the frames, damped band feedback):
the generated last frame becomes the next chunk's current frame, the history holds the six entries before it (real
frames first, then generated ones), and the DINO history holds the DINO features of each history frame decoded alone.
At every chunk the predictions of dualwm/eval/forecast.py are scored against the real future.

  python scripts/eval/forecast_probe.py --ckpt dualwm_3v.pt --packed_root $DATA/droid_packed --meta_dir $DATA/meta \
      --num_windows 256 --chunks 6 --shard 0/8 --out runs/forecast/dualwm
  python scripts/eval/forecast_probe.py --summarize runs/forecast/dualwm

Sampler noise comes from the global random generator, seeded once per shard, so runs are noise-paired only between
runs with the same window list and shard layout.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from dataclasses import replace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dualwm.config import DualWMConfig                              # noqa: E402
from dualwm.data.droid import DroidWindows                          # noqa: E402
from dualwm.eval.forecast import score_chunk                        # noqa: E402
from dualwm.models.load import build_model                          # noqa: E402
from dualwm.models.sampler import encode_actions, sample_window     # noqa: E402

NH, CHUNK, STRIDE = 6, 5, 4


@torch.no_grad()
def rollout_window(model, w, n_chunks, a, dev, dt):
    """One rollout with probes; -> one row per chunk."""
    lat = w["latent"][None].to(dev, dt)
    act = w["action"][None].to(dev, dt)
    text = [w["text"]]
    buf_f = [lat[:, i] for i in range(NH + 1)]
    buf_a = [act[:, i] for i in range(NH + 1)]
    buf_dino = [None] * (NH + 1)
    hidx = list(range(-(NH + 1), -1))

    def feat(i):
        if buf_dino[i] is None:
            buf_dino[i] = model.dino_history(buf_f[i][:, None].to(dt))[:, 0]
        return buf_dino[i]

    rows = []
    for step in range(n_chunks):
        cur_i = NH + step * STRIDE
        if cur_i + CHUNK > act.shape[1]:
            break
        hist = torch.stack([buf_f[i] for i in hidx], 1)
        current = buf_f[-1]
        aw = torch.cat([torch.stack([buf_a[i] for i in hidx], 1), act[:, cur_i:cur_i + CHUNK]], 1)
        ah = encode_actions(model, aw, text)
        dh = torch.stack([feat(i) for i in hidx], 1)
        # the sampler's initial noise, drawn from the global generator as the sampler itself would
        eps = torch.randn((1, CHUNK, 4) + tuple(current.shape[-2:]), device=dev, dtype=dt)
        kw = dict(num_frames=CHUNK, min_guidance_scale=a.min_guidance_scale, max_guidance_scale=a.max_guidance_scale,
                  feedback=a.feedback, band=a.band, dino_history=dh)
        o = sample_window(model, current, hist, ah, num_inference_steps=a.steps, latents=eps, return_x0=True, **kw)
        # the one-step latents and the generated window as float32 guided x0 estimates (first and last step)
        sc = score_chunk(model, lat[:, cur_i:cur_i + CHUNK], current, o.forecast.float(), o.last_estimate.float(),
                         o.x0_last, o.x0_first)
        rows.append(dict(chunk=step, **sc))
        nxt = cur_i + STRIDE
        buf_f.append(o.latents[:, -1])
        buf_a.append(act[:, min(nxt, act.shape[1] - 1)])
        buf_dino.append(None)
    return rows


def run(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    dev, dt = torch.device("cuda"), torch.bfloat16
    cfg = DualWMConfig(packed_root=a.packed_root, meta_dir=a.meta_dir)
    model = build_model(a.ckpt, cfg, device=dev, dtype=dt)
    ds = DroidWindows(replace(cfg, num_frames=STRIDE * a.chunks + 1), "val", his_dropout=False, sparse_history=True)
    n = min(a.num_windows, len(ds))
    idxs = torch.randperm(len(ds), generator=torch.Generator().manual_seed(a.seed))[:n].tolist()
    si, sn = (int(x) for x in a.shard.split("/"))
    os.makedirs(a.out, exist_ok=True)
    out = []
    for wid, idx in list(enumerate(idxs))[si::sn]:
        if a.windows and wid not in a.windows:
            continue
        e = ds.samples[idx % len(ds.samples)]
        w = ds.window(e["episode_id"], e["frame_ids"][0], skip=1)
        for r in rollout_window(model, w, a.chunks, a, dev, dt):
            out.append(dict(window=wid, episode=int(e["episode_id"]), **r))
            print(f"[forecast] window {wid} chunk {r['chunk']}: " + " ".join(
                f"{k} {v:.3f}" for k, v in r.items() if k.endswith(("_ext1", "_wrist"))), flush=True)
        json.dump(out, open(os.path.join(a.out, f"rows_shard{si}of{sn}.json"), "w"))


def summarize(a):
    rows = [r for f in sorted(glob.glob(os.path.join(a.summarize, "rows_shard*.json"))) for r in json.load(open(f))]
    rng = np.random.default_rng(0)
    groups = {"exterior": ("ext1", "ext2"), "wrist": ("wrist",)}

    def per_window(name, grp, c):
        return {r["window"]: (r["episode"], float(np.mean([r[f"{name}_{v}"] for v in groups[grp]])))
                for r in rows if r["chunk"] == c and all(f"{name}_{v}" in r for v in groups[grp])}

    chunks = sorted({0, 5} & {r["chunk"] for r in rows}) or sorted({r["chunk"] for r in rows})
    print(f"{len({r['window'] for r in rows})} windows; mean cosine to the real future's DINO features")
    print(f"{'prediction':12s} " + " ".join(f"{g[:5]} c{c}" for g in groups for c in chunks))
    for name in ("copy", "x0first", "forecast", "head_last", "sample"):
        vals = [per_window(name, g, c) for g in groups for c in chunks]
        print(f"{name:12s} " + " ".join(f"{np.mean([v for _, v in d.values()]):8.3f}" if d else "      --" for d in vals))
    print("paired differences, 95% bootstrap intervals over episodes:")
    for g in groups:
        for c in chunks:
            f = per_window("forecast", g, c)
            for other in ("copy", "sample"):
                o = per_window(other, g, c)
                ks = sorted(set(f) & set(o))
                by_ep = {}
                for k in ks:
                    by_ep.setdefault(f[k][0], []).append(f[k][1] - o[k][1])
                eps = list(by_ep)
                d = np.array([np.mean(by_ep[e]) for e in eps])
                cnt = np.array([len(by_ep[e]) for e in eps])
                mean = float(np.sum(d * cnt) / np.sum(cnt))
                bs = []
                for _ in range(4000):
                    j = rng.integers(0, len(eps), len(eps))
                    bs.append(np.sum(d[j] * cnt[j]) / np.sum(cnt[j]))
                print(f"  {g:8s} chunk {c}: forecast - {other:6s} {mean:+.3f} [{np.percentile(bs, 2.5):+.3f}, "
                      f"{np.percentile(bs, 97.5):+.3f}] ({len(ks)} windows, {len(eps)} episodes)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summarize", default=None, help="a run directory: print the table instead of running")
    p.add_argument("--ckpt"); p.add_argument("--packed_root"); p.add_argument("--meta_dir"); p.add_argument("--out")
    p.add_argument("--num_windows", type=int, default=256)
    p.add_argument("--chunks", type=int, default=6, help="chunks per rollout (the table reports chunks 0 and 5)")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--windows", default="", help="comma-separated window ids to run (default: all of the shard)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--min_guidance_scale", type=float, default=1.0)
    p.add_argument("--max_guidance_scale", type=float, default=2.0)
    p.add_argument("--feedback", default="damped", choices=["damped", "chain", "forecast", "none"])
    p.add_argument("--band", default="1,20", help="sigma_lo,sigma_hi of the feedback band, or 'none'")
    a = p.parse_args()
    if a.summarize:
        return summarize(a)
    a.band = None if a.band.lower() == "none" else tuple(float(x) for x in a.band.split(","))
    a.windows = {int(x) for x in a.windows.split(",") if x.strip()}
    run(a)


if __name__ == "__main__":
    main()
