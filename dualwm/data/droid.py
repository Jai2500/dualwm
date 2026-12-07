"""DROID windows from the packed SVD latents (dualwm/data/packed_reader.py).

A window has num_history = 6 history frames, the current frame and num_frames - 1 = 4 new frames, at 5 Hz. In training the
frame step `skip` is 1 or 2 (5 or 2.5 Hz) and the history is sparse: frames 4, 8, ..., 24 steps back (0.8 to 4.8 s at
skip 1). For 15 % of the training windows every history slot holds the current frame (history dropout, as Ctrl-World).

Each item:
  latent  (nh + T, 4, V*24, 40)  SVD latents of the views (ext1, ext2, wrist) stacked along the height, dataset scale
  action  (nh + T, 7)            end-effector position, Euler angles (xyz) and gripper in the robot base frame,
                                 scaled to [-1, 1] by the 1st / 99th percentiles in stat.json
  text    str                    the episode's first instruction ("" if none)
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from dualwm.data.packed_reader import BundledEpisodeReader, PackedEpisodeReader

VIEWS = ("ext1", "ext2", "wrist")


def normalize_bound(data, p01, p99, eps: float = 1e-8):
    return np.clip(2 * (data - p01) / (p99 - p01 + eps) - 1, -1, 1)


def load_stat(meta_dir: str):
    with open(os.path.join(meta_dir, "stat.json")) as f:
        st = json.load(f)
    return np.array(st["state_01"])[None, :], np.array(st["state_99"])[None, :]


def open_reader(packed_root: str, split: str):
    if os.path.isdir(os.path.join(packed_root, "bundles", split)):
        return BundledEpisodeReader(packed_root, split=split)
    return PackedEpisodeReader(packed_root, split=split)


class DroidWindows(Dataset):
    def __init__(self, cfg, split: str = "train", his_dropout: bool = True, sparse_history: bool = True):
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.his_dropout = his_dropout
        self.sparse_history = sparse_history
        with open(os.path.join(cfg.meta_dir, f"{split}_sample.json")) as f:
            self.samples = json.load(f)
        self.p01, self.p99 = load_stat(cfg.meta_dir)
        self.reader = open_reader(cfg.packed_root, split)
        self.view_select = getattr(cfg, "view_select", None) or None
        self.seed = int(getattr(cfg, "seed", 0) or 0)

    def __len__(self):
        return len(self.samples)

    def frame_ids(self, frame_now: int, n_joint: int, skip: int, drop_history: bool = False):
        """The window's 5 Hz frame indices, history first, clipped to the episode."""
        nh, nf = int(self.cfg.num_history), int(self.cfg.num_frames)
        frame_len = np.floor((int(n_joint) - 1) / int(self.cfg.down_sample))
        skip_his = 0 if drop_history else (int(skip * 4) if self.sparse_history else skip)
        ids = [int(frame_now - i * skip_his) for i in range(nh, 0, -1)] + [int(frame_now)]
        ids += [int(frame_now + i * skip) for i in range(1, nf)]
        return [int(i) for i in np.clip(np.array(ids), 0, frame_len).tolist()]

    def window(self, episode_id: int, frame_now: int, skip: int = 1, drop_history: bool = False, view: str | None = None) -> dict:
        """The window of an episode around 5 Hz frame `frame_now` (deterministic). view: "ext1", "ext2" or "wrist" keeps
        that camera's rows only (the exterior-only model takes one exterior camera); None keeps the three views."""
        box = {}

        def pick(hdr):
            box["ids"] = self.frame_ids(frame_now, int(hdr["n_joint"]), skip, drop_history)
            return box["ids"]

        ep = self.reader.read_with(int(episode_id), pick)
        ids = box["ids"]
        lat = torch.cat([torch.from_numpy(ep.latent("rgb", v)) for v in range(ep.num_views)], dim=2).float()
        state_id = np.array(ids) * int(self.cfg.down_sample)
        cart = ep.cartesian[state_id]
        grip = ep.gripper[state_id]
        if grip.ndim == 1:
            grip = grip[:, None]
        action = normalize_bound(np.concatenate((cart, grip), axis=-1), self.p01, self.p99)
        if view is not None:
            vh = lat.shape[-2] // ep.num_views
            v = VIEWS.index(view)
            lat = lat[..., v * vh:(v + 1) * vh, :].contiguous()
        return {"latent": lat, "action": torch.tensor(action).float(), "text": ep.texts[0] if ep.texts else "",
                "episode_id": int(episode_id), "frame_ids": ids}

    def __getitem__(self, index):
        sample = self.samples[index % len(self.samples)]
        skip = random.randint(1, 2) if self.split != "val" else 1
        drop = bool(self.his_dropout and random.random() < 0.15)
        data = self.window(sample["episode_id"], sample["frame_ids"][0], skip, drop)
        if self.view_select is not None:
            self._select_view(data, index)
        if self.split == "train":
            data.pop("episode_id"); data.pop("frame_ids")
        return data

    def _select_view(self, data, index):
        """Keep one view's rows of the latent. ext_random draws ext1 or ext2 from a generator keyed by (seed, index)."""
        lat = data["latent"]
        vh = lat.shape[-2] // 3
        if self.view_select == "ext_random":
            v = int(np.random.default_rng([self.seed & 0xFFFFFFFF, 11, int(index) & 0xFFFFFFFF]).integers(0, 2))
        else:
            v = VIEWS.index(self.view_select)
        data["latent"] = lat[..., v * vh:(v + 1) * vh, :].contiguous()
        data["view_id"] = torch.tensor(v, dtype=torch.int64)
