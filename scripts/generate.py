"""Generate one chunk (0.8 s) of video for a DROID window and save it next to the real frames.

  python scripts/generate.py --ckpt 3view --packed_root $DATA/droid_packed --meta_dir $DATA/meta \
      --episode 12345 --frame 60 --out out/demo

Writes <out>/window.png (rows: the views; columns: the current frame and the 4 generated frames, real frames below
each generated row) and <out>/forecast_cos.txt (cosine between the DINO forecast and the real frames' DINO features,
per view).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dualwm.config import DualWMConfig                                        # noqa: E402
from dualwm.data.droid import VIEWS, DroidWindows                             # noqa: E402
from dualwm.models.load import build_model                                    # noqa: E402
from dualwm.models.sampler import encode_actions, sample_window               # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="checkpoint file, or 3view / exterior (the released models, from the Hub)")
    p.add_argument("--packed_root", required=True)
    p.add_argument("--meta_dir", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--episode", type=int, default=None, help="episode id (default: the first window of the split)")
    p.add_argument("--frame", type=int, default=None, help="5 Hz index of the current frame")
    p.add_argument("--view", default=None, choices=["ext1", "ext2", "wrist"],
                   help="one camera (the exterior-only model: ext1 or ext2); default: the three views")
    p.add_argument("--feedback", default="damped", choices=["damped", "chain", "forecast", "none"])
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out/demo")
    a = p.parse_args()

    cfg = DualWMConfig(packed_root=a.packed_root, meta_dir=a.meta_dir)
    ds = DroidWindows(cfg, a.split, his_dropout=False)
    if a.episode is None:
        a.episode, a.frame = ds.samples[0]["episode_id"], ds.samples[0]["frame_ids"][0]
    w = ds.window(a.episode, a.frame, view=a.view)
    dev = torch.device("cuda")
    model = build_model(a.ckpt, cfg, device=dev, dtype=torch.bfloat16)

    nh = cfg.num_history
    lat = w["latent"][None].to(dev, torch.bfloat16)
    act = w["action"][None].to(dev, torch.bfloat16)
    his, cur = lat[:, :nh], lat[:, nh]
    torch.manual_seed(a.seed)
    out = sample_window(model, cur, his, encode_actions(model, act, [w["text"]]), num_inference_steps=a.steps,
                        feedback=a.feedback, dino_history=model.dino_history(his))
    with torch.no_grad():
        pred = model.decode_views(out.latents)[0]                       # (V, T, 3, H, W) in [0, 1]
        real = model.decode_views(lat[:, nh:])[0]
        z = model.dino_targets(lat[:, nh:])                              # (1, T, 768, VH, W)
    os.makedirs(a.out, exist_ok=True)
    V, T = pred.shape[:2]
    rows = []
    for v in range(V):
        rows.append(torch.cat(list(pred[v]), -1))
        rows.append(torch.cat(list(real[v]), -1))
    img = (torch.cat(rows, -2).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(img).save(os.path.join(a.out, "window.png"))
    cos = F.cosine_similarity(out.forecast.float(), z.float(), dim=2)[0, 1:]     # frames 1..4
    vh = cos.shape[-2] // V
    with open(os.path.join(a.out, "forecast_cos.txt"), "w") as f:
        f.write(f"episode {a.episode} frame {a.frame}: \"{w['text']}\"\n")
        for v in range(V):
            f.write(f"{VIEWS[v] if V == 3 else a.view}: {float(cos[:, v * vh:(v + 1) * vh].mean()):.3f}\n")
    print(open(os.path.join(a.out, "forecast_cos.txt")).read())


if __name__ == "__main__":
    main()
