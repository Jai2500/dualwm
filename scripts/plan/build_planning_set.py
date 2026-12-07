"""Build the episode files of the DROID planning windows from the raw DROID release (DROID 1.0.1, raw format).

The windows (droid_*.jsonl from scripts/plan/make_lists.py) name their DROID episode (`droid_dir`, relative to the raw release's root)
and the episode file to write (`path`). Each file holds, in the layout of the lab set released with JEPA-WMs (so the
same files also serve that code base's loader): episode_data/observation/{cartesian_position, gripper_position,
joint_position} from trajectory.h5 (observation/robot_state) and the frames of exterior_image_1_left (DROID's ext1
camera), exterior_image_2_left (ext2) and wrist_image_left (the wrist camera) at the native 1280 x 720, decoded from
recordings/MP4/<serial>.mp4 with ffmpeg (mediapy). The episode length is N = min(trajectory, every video). Only the
frames a planner reads are stored (the context frames 0.8 s apart and the action-step frames of every window); the
others are zero, and the stored indices are kept in the attribute `written`.

  python scripts/plan/build_planning_set.py --droid_raw /data/droid_raw/1.0.1 --out $PLAN_DATA \
      --episodes $LISTS/droid_cloth.jsonl $LISTS/droid_other.jsonl $LISTS/droid_subtasks.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import h5py
import numpy as np

CAMS = {"exterior_image_1_left": "ext1", "exterior_image_2_left": "ext2", "wrist_image_left": "wrist"}
N_CTX, CTX_RAW = 7, 12                 # 7 context frames, 0.8 s apart at 15 Hz


def camera_videos(ep_dir):
    """{ext1, ext2, wrist: mp4 path} from the episode's metadata_<uuid>.json (ext1_cam_serial, ...)."""
    meta = json.load(open(glob.glob(os.path.join(ep_dir, "metadata_*.json"))[0]))
    return {v: os.path.join(ep_dir, "recordings", "MP4", f"{meta[f'{v}_cam_serial']}.mp4") for v in CAMS.values()}


def n_frames(mp4):
    import mediapy
    with mediapy.VideoReader(mp4) as r:
        return int(r.num_images), tuple(r.shape)


def read_frames(mp4, want):
    """The frames with the given indices, decoded in sequence."""
    import mediapy
    want = sorted(set(int(i) for i in want))
    out, k = {}, 0
    with mediapy.VideoReader(mp4) as r:
        for i, fr in enumerate(r):
            if i == want[k]:
                out[i] = np.asarray(fr)
                k += 1
                if k == len(want):
                    break
    assert len(out) == len(want), f"{mp4}: read {len(out)} of {len(want)} frames"
    return out


def needed_frames(win):
    """Context frames (0.8 s apart, clamped at 0) and the action-step frames of a window (at least 8 steps, as the
    lab set's loader reads)."""
    s, step, n = int(win["start"]), int(win["step_raw"]), len(win["frames"]) - 1
    return ({s + step * k for k in range(max(9, n + 2))} | {max(0, s - CTX_RAW * k) for k in range(N_CTX)}
            | {int(f) for f in win["frames"]})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--droid_raw", required=True, help="root of the raw DROID release (contains <lab>/success/...)")
    p.add_argument("--out", required=True, help="data root; the windows' `path` entries are written below it")
    p.add_argument("--episodes", nargs="+", required=True)
    p.add_argument("--ffmpeg", default=None, help="ffmpeg binary for mediapy (default: on PATH)")
    a = p.parse_args()
    if a.ffmpeg:
        import mediapy
        mediapy.set_ffmpeg(a.ffmpeg)
    by_file = defaultdict(list)
    for lst in a.episodes:
        for line in open(lst):
            w = json.loads(line)
            by_file[w["path"]].append(w)
    for rel, wins in sorted(by_file.items()):
        path = os.path.join(a.out, rel)
        if os.path.exists(path):
            with h5py.File(path) as h:
                if h.attrs.get("done", False):
                    print(f"have {rel}")
                    continue
        ep_dir = os.path.join(a.droid_raw, wins[0]["droid_dir"])
        with h5py.File(os.path.join(ep_dir, "trajectory.h5")) as f:
            rs = f["observation/robot_state"]
            cart = np.asarray(rs["cartesian_position"], np.float64)
            grip = np.asarray(rs["gripper_position"], np.float64)
            joints = np.asarray(rs["joint_positions"], np.float64)
        videos = camera_videos(ep_dir)
        info = {k: n_frames(videos[v]) for k, v in CAMS.items()}
        N = min([len(cart)] + [n for n, _ in info.values()])
        if "T" in wins[0] and int(wins[0]["T"]) != N:
            raise RuntimeError(f"{rel}: episode length {N}, the window list says {wins[0]['T']}")
        need = sorted(x for x in set().union(*(needed_frames(w) for w in wins)) if x < N)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with h5py.File(tmp, "w") as h:
            o = h.create_group("episode_data/observation")
            o["cartesian_position"] = cart[:N]
            o["gripper_position"] = grip[:N]
            o["joint_position"] = joints[:N]
            for k, v in CAMS.items():
                shp = info[k][1]
                d = o.create_dataset(k, shape=(N, shp[0], shp[1], 3), dtype=np.uint8, chunks=(1, shp[0], shp[1], 3),
                                     compression="lzf", fillvalue=0)
                for j, img in read_frames(videos[v], need).items():
                    d[j] = img
            h.attrs["written"] = np.asarray(need, np.int64)
            h.attrs["droid_dir"] = wins[0]["droid_dir"]
            h.attrs["done"] = True
        os.replace(tmp, path)
        print(f"wrote {rel}: N {N}, {len(need)} frames", flush=True)


if __name__ == "__main__":
    main()
