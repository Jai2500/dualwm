"""Goal-image planning: the cost of candidate end-effector paths under DualWM's DINO-space rollout.

The cost of a candidate is J = 1 - cos(z_{K-1}, z_g), averaged over the cells, between the DINO forecast of the last
frame of the last chunk and the goal's DINO features z_g = DINO(Dec(Enc(goal))). The three-view model sees ext1, ext2
and the wrist camera stacked in one input; a one-view model (exterior only) is rolled out once per requested camera and
the costs are averaged.
"""
from __future__ import annotations

import numpy as np
import torch

from dualwm.planning.actions import normalize_rows
from dualwm.planning.rollout import NH, DinoRollout, cos_cells

VIEWS = ("ext1", "ext2", "wrist")
N_CTX = NH + 1


class GoalPlanner:
    def __init__(self, model, p01, p99, batch: int = 16, dtype=torch.bfloat16):
        self.R = DinoRollout(model, dtype=dtype)
        self.p01, self.p99 = np.asarray(p01, np.float64), np.asarray(p99, np.float64)
        self.batch = int(batch)

    def rows(self, cart, grip):
        return normalize_rows(cart, grip, self.p01, self.p99)

    @torch.no_grad()
    def context(self, obs: dict, goal: dict, cart, grip, text: str, seed: int, views):
        """obs {view: (7, H, W, 3) uint8} the history frames and the current frame (oldest first), goal {view: (H, W, 3)},
        cart (7, 6) flange poses and grip (7,) gripper states of those frames, text the instruction, seed the request's
        seed (autoencoder sample per camera: seed * 7919 + camera index; rollout noise: seed).
        views: ["ext1", "ext2", "wrist"] for the three-view model, else the cameras of a one-view model."""
        views = [v for v in VIEWS if v in views]                         # model order: ext1, ext2, wrist
        stacked = views == list(VIEWS)
        lat, glat = {}, {}
        for v in views:
            z = self.R.encode_frames(np.concatenate([np.asarray(obs[v]), np.asarray(goal[v])[None]], 0),
                                     int(seed) * 7919 + VIEWS.index(v))
            lat[v], glat[v] = z[:N_CTX], z[N_CTX:N_CTX + 1]
        groups = []
        for g in ([views] if stacked else [[v] for v in views]):
            gl = torch.cat([glat[v] for v in g], 2)[0]                        # (4, 24 V, 40)
            groups.append(dict(views=g, latents=torch.cat([lat[v] for v in g], 2).cpu(), cache={},
                               goal=self.R.goal_features(gl)))
        return dict(groups=groups, text=str(text), seed=int(seed), hist_rows=self.rows(cart, grip))

    @torch.no_grad()
    def cost(self, ctx, poses, grips, n_chunks: int):
        """poses (K, 4H, 6) and grips (K, 4H) at the window frames 1..4H -> (K,) costs."""
        K = poses.shape[0]
        out = np.zeros(K)
        for b0 in range(0, K, self.batch):
            sl = range(b0, min(K, b0 + self.batch))
            acts = torch.stack([torch.as_tensor(np.concatenate([ctx["hist_rows"], self.rows(poses[i], grips[i])], 0),
                                                dtype=torch.float32) for i in sl])
            cs = []
            for grp in ctx["groups"]:
                outs = self.R.rollout(grp["latents"], ctx["text"], acts, n_chunks, ctx["seed"], grp["cache"])
                err = 1 - cos_cells(outs[-1]["forecast"][:, -1], grp["goal"][None])
                cs.append(err.float().mean((-2, -1)))
            out[b0:b0 + len(sl)] = torch.stack(cs, 1).mean(1).double().cpu().numpy()
        return out
