"""Step 2 of the data pipeline: encode every episode's three camera videos with the SVD VAE and write one packed record
per episode (episodes/<split>/<ep % 256:03d>/<ep>.pack, RGB latents only).

Per episode and camera (ext1, ext2, wrist), as the paper's training data:
  - read recordings/MP4/<serial>.mp4 (1280 x 720, 15 Hz) and trajectory.h5; keep N = min(video frames, robot states)
    frames
  - keep every third frame (15 Hz -> 5 Hz), scale to [-1, 1], resize to 192 x 320 (bilinear, no antialiasing)
  - encode with the SVD VAE in bfloat16 in batches of 64, draw from the posterior (latent_dist.sample()) and multiply
    by the VAE scaling factor (0.18215)
  - truncate the three views to a common length
The header stores the instructions, n_joint (the number of 15 Hz robot states) and the 15 Hz end-effector pose
(observation/robot_state/cartesian_position: position and xyz Euler angles in the robot base frame) and gripper
position (observation/robot_state/gripper_position).

The posterior draw uses a generator seeded by (--seed, episode, camera). The paper's latents were drawn from an unseeded
generator, so re-encoded latents match them in distribution, not bit for bit (docs/DATA.md).

Episodes with fewer than 6 usable frames are skipped (no record). Run one process per GPU over shards of the index
(resumable: existing records are skipped):
    python scripts/data/encode_latents.py --index data/droid_index.jsonl --out data/droid_packed \
        --svd_path $DUALWM_SVD_PATH --worker_idx $i --num_workers $n
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from dualwm.data.packed_reader import build_record, episode_path          # noqa: E402

ROLES = ("ext1", "ext2", "wrist")
TARGET_SIZE = (192, 320)
FRAME_SKIP = 3                    # 15 Hz -> 5 Hz
VAE_BATCH = 64


def read_states(h5_path: str) -> dict:
    with h5py.File(h5_path, "r") as f:
        return {"cartesian_position": f["observation/robot_state/cartesian_position"][...].tolist(),
                "gripper_position": f["observation/robot_state/gripper_position"][...].tolist(),
                "n_joint": int(f["observation/robot_state/joint_positions"].shape[0])}


def read_video(path: str) -> np.ndarray:
    import mediapy
    return np.asarray(mediapy.read_video(path))                                  # (T, 720, 1280, 3) uint8


@torch.no_grad()
def encode_frames(frames_u8: np.ndarray, vae, device, generator=None, posterior: str = "sample") -> torch.Tensor:
    """(T, H, W, 3) uint8 -> (T, 4, 24, 40) float32 latents (scaled by the VAE scaling factor)."""
    t = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float() / 255.0 * 2.0 - 1.0
    t = F.interpolate(t, size=TARGET_SIZE, mode="bilinear", align_corners=False)
    out = []
    for i in range(0, len(t), VAE_BATCH):
        dist = vae.encode(t[i:i + VAE_BATCH].to(device, dtype=vae.dtype)).latent_dist
        z = dist.mean if posterior == "mean" else dist.sample(generator=generator)
        out.append((z * vae.config.scaling_factor).to(torch.float32).cpu())
    return torch.cat(out)


def encode_episode(row: dict, vae, device, seed: int, posterior: str = "sample") -> dict:
    """-> {"tensors": {("rgb", cam): (F, 4, 24, 40)}, "texts", "cartesian_position", "gripper_position", "n_joint"}."""
    st = read_states(row["h5"])
    T_traj = len(st["cartesian_position"])
    lats = []
    for cam, role in enumerate(ROLES):
        rgb = read_video(row["mp4"][role])
        N = min(rgb.shape[0], T_traj)
        if N < 2 * FRAME_SKIP:
            raise ValueError(f"episode {row['episode_id']}: only {N} frames")
        g = torch.Generator(device=device).manual_seed(int(seed) * 1_000_003 + int(row["episode_id"]) * 7 + cam)
        lats.append(encode_frames(np.ascontiguousarray(rgb[:N][::FRAME_SKIP]), vae, device, g, posterior))
        del rgb
    n = min(l.shape[0] for l in lats)
    return {"tensors": {("rgb", cam): lats[cam][:n].numpy() for cam in range(len(ROLES))}, "texts": row["texts"],
            "cartesian_position": st["cartesian_position"], "gripper_position": st["gripper_position"],
            "n_joint": st["n_joint"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", required=True)
    p.add_argument("--out", required=True, help="packed root")
    p.add_argument("--svd_path", default=os.environ.get("DUALWM_SVD_PATH", "stabilityai/stable-video-diffusion-img2vid"))
    p.add_argument("--worker_idx", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    p.add_argument("--split", default="", help="only this split (default: both)")
    p.add_argument("--episode_ids", default="", help="comma-separated ids (default: all)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--posterior", choices=["sample", "mean"], default="sample")
    a = p.parse_args()

    from diffusers.models.autoencoders.autoencoder_kl_temporal_decoder import AutoencoderKLTemporalDecoder
    with open(a.index) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if a.split:
        rows = [r for r in rows if r["split"] == a.split]
    if a.episode_ids:
        keep = {int(x) for x in a.episode_ids.split(",")}
        rows = [r for r in rows if int(r["episode_id"]) in keep]
    rows = rows[a.worker_idx::a.num_workers]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = AutoencoderKLTemporalDecoder.from_pretrained(a.svd_path, subfolder="vae").to(device, torch.bfloat16).eval()
    print(f"[encode] worker {a.worker_idx}/{a.num_workers}: {len(rows)} episodes -> {a.out}", flush=True)
    t0, n_ok, n_skip, n_err = time.time(), 0, 0, 0
    for i, row in enumerate(rows):
        path = episode_path(a.out, row["split"], row["episode_id"])
        if os.path.isfile(path):
            n_skip += 1
            continue
        try:
            e = encode_episode(row, vae, device, a.seed, a.posterior)
            rec = build_record(row["episode_id"], e["tensors"], e["texts"], e["cartesian_position"],
                               e["gripper_position"], e["n_joint"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".tmp", "wb") as f:
                f.write(rec)
            os.replace(path + ".tmp", path)
            n_ok += 1
        except Exception:                      # noqa: BLE001 -- report and continue with the next episode
            n_err += 1
            traceback.print_exc()
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            r = (i + 1) / max(time.time() - t0, 1e-6)
            print(f"[encode] {i + 1}/{len(rows)} ok {n_ok} skip {n_skip} err {n_err} ({r:.2f} ep/s)", flush=True)


if __name__ == "__main__":
    main()
