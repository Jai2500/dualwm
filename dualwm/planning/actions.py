"""End-effector action steps -> the model's 5 Hz action rows.

An action step is [dx, dy, dz (m, robot base frame), rotation (Euler 'xyz' of R_{t+1} R_t^T), d gripper], as in the
DROID offline protocol. The steps are integrated from the current flange pose; the poses at the window frames (5 Hz)
are interpolated within each step (positions and gripper linearly, rotations along the step's rotation vector).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

FRAME_S = 0.2                         # 5 Hz window frames


def steps_to_frames(cart0, g0, steps, n_frames: int, step_s: float):
    """cart0 (6,) flange pose [x y z roll pitch yaw] now, g0 gripper now (0 open .. 1 closed), steps (K, S, 7) per-step
    deltas of K candidates, each step lasting step_s seconds -> poses (K, n_frames, 6) and gripper (K, n_frames) at the
    window frames 1..n_frames (FRAME_S apart); the gripper is clipped to [0, 1]."""
    steps = np.asarray(steps, np.float64)
    K, S = steps.shape[0], steps.shape[1]
    xyz = [np.repeat(np.asarray(cart0, np.float64)[None, :3], K, 0)]
    rot = [R.from_euler("xyz", np.repeat(np.asarray(cart0, np.float64)[None, 3:6], K, 0))]
    grip = [np.full(K, float(g0))]
    rotvec = []
    for s in range(S):
        xyz.append(xyz[-1] + steps[:, s, :3])
        d = R.from_euler("xyz", steps[:, s, 3:6])
        rotvec.append(d.as_rotvec())
        rot.append(d * rot[-1])
        grip.append(grip[-1] + steps[:, s, 6])
    pose = np.zeros((K, n_frames, 6))
    g = np.zeros((K, n_frames))
    for j in range(n_frames):
        t = FRAME_S * (j + 1)
        s = min(int(np.ceil(t / step_s - 1e-9)), S)            # the step this frame falls in (1..S)
        a = float(np.clip((t - (s - 1) * step_s) / step_s, 0.0, 1.0)) if s >= 1 else 0.0
        pose[:, j, :3] = xyz[s - 1] + a * (xyz[s] - xyz[s - 1])
        pose[:, j, 3:6] = (R.from_rotvec(a * rotvec[s - 1]) * rot[s - 1]).as_euler("xyz")
        g[:, j] = grip[s - 1] + a * (grip[s] - grip[s - 1])
    return pose, np.clip(g, 0.0, 1.0)


def normalize_rows(cart, grip, p01, p99):
    """poses (T, 6) + gripper (T,) -> (T, 7) rows scaled to [-1, 1] by the dataset's 1st / 99th percentiles."""
    a = np.concatenate([np.asarray(cart, np.float64), np.asarray(grip, np.float64).reshape(-1, 1)], 1)
    p01, p99 = np.asarray(p01, np.float64).reshape(1, -1), np.asarray(p99, np.float64).reshape(1, -1)
    return np.clip(2 * (a - p01) / (p99 - p01 + 1e-8) - 1, -1, 1)


def action_error(plan, recorded):
    """E (m): sum over x, y, z of |sum_t planned_t - sum_t recorded_t|, the protocol's action error."""
    plan, recorded = np.asarray(plan, np.float64), np.asarray(recorded, np.float64)
    return float(np.abs(plan[:, :3].sum(0) - recorded[:, :3].sum(0)).sum())
