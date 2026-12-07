"""Step 4 of the data pipeline: the window lists and action statistics that DroidWindows reads, built from the packed
records (deterministic: the same packed data always gives the same files).

  <meta_dir>/train_sample.json, val_sample.json   [{"episode_id": e, "frame_ids": [f]}, ...]: one entry per window
                                                  start, every 5 Hz frame f of an episode with F latent frames,
                                                  0 <= f < max(1, F - 4), sorted by (episode_id, f)
  <meta_dir>/stat.json                            {"state_01", "state_99"}: the 1st / 99th percentiles (numpy, linear
                                                  interpolation) of the 7-d state (end-effector position, xyz Euler
                                                  angles, gripper) at the training windows' start frames (15 Hz index
                                                  3 f); actions are scaled to [-1, 1] by them

The script prints order-independent SHA-256 checksums of the window sets and of stat.json, to compare with docs/DATA.md.

    python scripts/data/make_meta.py --packed_root data/droid_packed --out data/droid_meta
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from dualwm.data.packed_reader import BundledEpisodeReader, PackedEpisodeReader      # noqa: E402

WINDOW_TAIL = 4          # the last 4 frames of an episode start no window (as Ctrl-World's lists)
FRAME_SKIP = 3           # latents at 5 Hz, robot states at 15 Hz


def _reader(root, split):
    if os.path.isdir(os.path.join(root, "bundles", split)):
        return BundledEpisodeReader(root, split, header_cache=0)
    return PackedEpisodeReader(root, split, header_cache=0)


def windows_and_states(root, split, with_states):
    """-> sorted list of (episode_id, start frame), and the 7-d start states in the same order (or None)."""
    r = _reader(root, split)
    win, states = [], []
    for ep in sorted(int(e) for e in r.episodes()):
        h = r.header(ep)
        n = int(h["tensors"][0]["shape"][0])
        starts = range(0, max(1, n - WINDOW_TAIL))
        win += [(ep, f) for f in starts]
        if with_states:
            cart, grip = h["cartesian_position"], h["gripper_position"]
            states += [list(cart[FRAME_SKIP * f]) + [grip[FRAME_SKIP * f]] for f in starts]
    return win, (np.array(states, dtype=np.float64) if with_states else None)


def window_checksum(win) -> str:
    """SHA-256 of the window set, independent of its order."""
    a = np.array(sorted(win), dtype="<i8")
    return hashlib.sha256(a.tobytes()).hexdigest()


def stat_checksum(stat: dict) -> str:
    return hashlib.sha256(json.dumps(stat, sort_keys=True).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--packed_root", required=True)
    p.add_argument("--out", required=True, help="meta dir to write")
    p.add_argument("--shuffle_seed", type=int, default=None, help="shuffle the lists with this seed (default: sorted)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for split in ("train", "val"):
        win, st = windows_and_states(a.packed_root, split, with_states=(split == "train"))
        if split == "train":
            stat = {"state_01": np.percentile(st, 1, axis=0).tolist(), "state_99": np.percentile(st, 99, axis=0).tolist()}
            with open(os.path.join(a.out, "stat.json"), "w") as f:
                json.dump(stat, f)
            print(f"[meta] stat.json sha256 {stat_checksum(stat)}")
        print(f"[meta] {split}: {len(win)} windows over {len({e for e, _ in win})} episodes, "
              f"window-set sha256 {window_checksum(win)}")
        if a.shuffle_seed is not None:
            random.Random(a.shuffle_seed).shuffle(win)
        with open(os.path.join(a.out, f"{split}_sample.json"), "w") as f:
            json.dump([{"episode_id": int(e), "frame_ids": [int(x)]} for e, x in win], f)


if __name__ == "__main__":
    main()
