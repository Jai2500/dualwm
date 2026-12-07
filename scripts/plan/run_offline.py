"""Offline goal-image planning on DROID windows (the DROID protocol of JEPA-WMs, Terver et al. 2025).

Each window gives the current frames, a goal frame some action steps ahead and the recorded motion between them. The
planner optimizes end-effector action steps [dx, dy, dz, rotation, d gripper] with CEM (300 samples, 15 iterations,
10 elites); the cost of a candidate is 1 - cos between the DINO forecast of the last planned frame and the goal's DINO
features. The plan is executed open loop, and its action error is
    E = sum over x, y, z of |sum_t planned_t - sum_t recorded_t|   (m; reported in cm).

The window lists come from scripts/plan/make_lists.py; their DROID windows point to episode files built by
scripts/plan/build_planning_set.py, the lab windows to the lab set released with JEPA-WMs. Settings of the paper's runs:

  DROID sets (cloth, other tasks, subtasks), 15 Hz, action steps of 4 raw frames (0.27 s):
    python scripts/plan/run_offline.py --ckpt dualwm_3v.pt --episodes $LISTS/droid_cloth.jsonl \
        --data_root $PLAN_DATA --meta_dir $DATA/droid_meta --views ext1,ext2,wrist --crop native --step_raw 4 \
        --out runs/plan/cloth_3v
  the exterior-only model: --ckpt dualwm_ext.pt --views ext2
  the lab set: --episodes $LISTS/lab.jsonl --data_root $JEPA_WMS_DATA --views ext2 --crop centre169 --hz_raw 30 --step_raw 8

Context: the current frame and six frames 0.8 s apart before it (frame 0 repeated before the recording starts).
Results: <out>/episodes.json (one record per window) and <out>/summary.json; scripts/plan/summarize.py combines runs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dualwm.config import DualWMConfig                                        # noqa: E402
from dualwm.data.droid import load_stat                                       # noqa: E402
from dualwm.models.load import build_model                                    # noqa: E402
from dualwm.planning.actions import action_error, steps_to_frames             # noqa: E402
from dualwm.planning.cem import cem                                           # noqa: E402
from dualwm.planning.planner import N_CTX, GoalPlanner                        # noqa: E402

CAM = {"ext1": "exterior_image_1_left", "ext2": "exterior_image_2_left", "wrist": "wrist_image_left"}
CHUNK_S = 0.8
# instructions of the lab set's tasks (its files carry none)
LAB_INSTRUCTIONS = {"liftcup": "lift the cup", "pickandplaceredcube": "pick up the red cube and place it",
                    "pickcube": "pick up the cube", "pickpen": "pick up the pen", "pickupcup": "pick up the cup",
                    "reachcup": "reach for the cup", "reachliftcup": "reach for the cup and lift it",
                    "brownboxpush": "push the brown box", "foldjacketsleeve": "fold the jacket sleeve"}


def lab_instruction(path):
    parts = Path(path).parts
    if "push_various_objects" in parts:
        return "push the " + parts[parts.index("push_various_objects") + 1].replace("_", " ").replace("pengiun", "penguin")
    task = parts[-3].rsplit("_v", 1)[0]
    return LAB_INSTRUCTIONS.get(task, task.replace("_", " "))


def to_frame(img, crop):
    """A recorded frame -> 720 x 1280 x 3 uint8 (the planner then squashes it to 192 x 320). native: DROID's 1280 x 720
    frames as they are; centre169: the centre 16:9 crop of a 640 x 480 frame; squash: the whole frame."""
    h, w = img.shape[:2]
    if crop == "native" and (h, w) == (720, 1280):
        return img
    if crop == "centre169":
        hh = int(round(w * 9 / 16))
        y0 = (h - hh) // 2
        img = img[y0:y0 + hh]
    return np.asarray(Image.fromarray(img).resize((1280, 720), Image.BILINEAR))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--episodes", required=True, help="a window list (JSON lines)")
    p.add_argument("--data_root", required=True, help="the directory the windows' `path` entries are relative to")
    p.add_argument("--out", required=True)
    p.add_argument("--meta_dir", required=True, help="directory with stat.json (the data pipeline's meta dir)")
    p.add_argument("--views", default="ext1,ext2,wrist")
    p.add_argument("--history", default="real", choices=["real", "fresh"],
                   help="real: the recorded context frames; fresh: the current frame and pose repeated 7 times")
    p.add_argument("--crop", default="native", choices=["native", "centre169", "squash"])
    p.add_argument("--step_raw", type=int, default=4, help="recorded frames per action step")
    p.add_argument("--hz_raw", type=float, default=15.0, help="frame rate of the recordings")
    p.add_argument("--ctx_raw", type=int, default=0, help="recorded frames between context frames (0: 0.8 s)")
    p.add_argument("--no_instruction", action="store_true")
    p.add_argument("--shard", default="0/1", help="i/n: windows i, i + n, ... of the list")
    p.add_argument("--n_samples", type=int, default=300)
    p.add_argument("--n_iters", type=int, default=15)
    p.add_argument("--n_elite", type=int, default=10)
    p.add_argument("--batch", type=int, default=16, help="candidates per network call")
    p.add_argument("--eval_seed", type=int, default=1)
    a = p.parse_args()

    p01, p99 = load_stat(a.meta_dir)
    cfg = DualWMConfig()
    model = build_model(a.ckpt, cfg)
    planner = GoalPlanner(model, p01[0], p99[0], batch=a.batch)
    views = a.views.split(",")
    step_s = a.step_raw / a.hz_raw
    ctx_raw = a.ctx_raw or int(round(CHUNK_S * a.hz_raw))
    eps = [json.loads(line) for line in open(a.episodes)]
    si, sn = (int(x) for x in a.shard.split("/"))
    eps = [dict(e, i=e.get("i", k)) for k, e in enumerate(eps)][si::sn]
    os.makedirs(a.out, exist_ok=True)
    rec_path = os.path.join(a.out, "episodes.json")
    rows = json.load(open(rec_path)) if os.path.exists(rec_path) else []
    done = {int(r["ep"]) for r in rows}
    for ep in eps:
        ei = int(ep["i"])
        if ei in done:
            continue
        t0 = time.time()
        path = os.path.join(a.data_root, ep["path"])
        with h5py.File(path) as f:
            o = f["episode_data/observation"]
            if any(CAM[v] not in o for v in views):
                print(f"[plan] window {ei}: no {[CAM[v] for v in views if CAM[v] not in o]}; skipped", flush=True)
                continue
            s, g = int(ep["frames"][0]), int(ep["frames"][-1])
            ctx_idx = ([max(0, s - ctx_raw * k) for k in range(N_CTX - 1, -1, -1)] if a.history == "real"
                       else [s] * N_CTX)
            cart = np.asarray(o["cartesian_position"], np.float64)
            grip = np.asarray(o["gripper_position"], np.float64).reshape(-1)
            obs = {v: np.stack([to_frame(o[CAM[v]][i], a.crop) for i in ctx_idx]) for v in views}
            goal = {v: to_frame(o[CAM[v]][g], a.crop) for v in views}
        text = "" if a.no_instruction else (ep.get("instruction") or lab_instruction(ep["path"]))
        n_steps = len(ep["frames"]) - 1
        H = int(np.ceil(n_steps * step_s / CHUNK_S - 1e-6))            # chunks that cover the action steps
        seed = a.eval_seed * 1000 + ei
        ctx = planner.context(obs, goal, cart[ctx_idx], np.clip(grip[ctx_idx], 0, 1), text, seed, views)
        cart0, g0 = cart[s], float(np.clip(grip[s], 0, 1))
        cost_fn = lambda Z: planner.cost(ctx, *steps_to_frames(cart0, g0, Z, 4 * H, step_s), H)
        gen = torch.Generator().manual_seed(a.eval_seed * 7919 + ei)
        plan, best = cem(cost_fn, gen, horizon=n_steps, n_samples=a.n_samples, n_iters=a.n_iters, n_elite=a.n_elite)
        gt = np.asarray(ep["gt_actions"], np.float64)
        assert gt.shape[0] == n_steps, (gt.shape, n_steps)
        E = action_error(plan, gt)
        E_freeze = action_error(np.zeros_like(gt), gt)
        c_plan, c_gt, c_frz = cost_fn(np.stack([plan, gt, np.zeros_like(gt)]))
        r = dict(ep=ei, path=ep["path"], episode=ep.get("traj_id", ep["path"]), group=ep.get("group", ""), start=s,
                 goal=g, E=E, E_freeze=E_freeze, end_err_cm=100 * float(np.linalg.norm(plan[:, :3].sum(0) - gt[:, :3].sum(0))),
                 rec_move_cm=100 * float(np.linalg.norm(gt[:, :3].sum(0))), grip_plan=float(plan[:, 6].sum()),
                 grip_rec=float(gt[:, 6].sum()), cost_plan=float(c_plan), cost_gt=float(c_gt), cost_freeze=float(c_frz),
                 cem_min_cost=best, plan=plan.tolist(), gt=gt.tolist(), n_steps=n_steps, H_chunks=H,
                 time_s=time.time() - t0)
        rows.append(r)
        print(f"[plan] window {ei}: E {100 * E:.2f} cm (no motion {100 * E_freeze:.2f}), cost plan {c_plan:.4f} / "
              f"recorded {c_gt:.4f} / no motion {c_frz:.4f}, {r['time_s']:.0f} s", flush=True)
        json.dump(rows, open(rec_path, "w"), indent=1)
    summ = dict(n=len(rows), mean_E_cm=100 * float(np.mean([r["E"] for r in rows])) if rows else float("nan"),
                mean_E_no_motion_cm=100 * float(np.mean([r["E_freeze"] for r in rows])) if rows else float("nan"),
                ckpt=os.path.basename(a.ckpt), views=views, history=a.history, crop=a.crop, step_raw=a.step_raw,
                hz_raw=a.hz_raw, ctx_raw=ctx_raw, n_samples=a.n_samples, n_iters=a.n_iters, n_elite=a.n_elite,
                eval_seed=a.eval_seed, episodes=os.path.basename(a.episodes), shard=a.shard)
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("[plan] " + json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
