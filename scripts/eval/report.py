"""Summaries of the generation evaluation, optionally paired against a reference run on the same windows.

  python scripts/eval/report.py sets RUN_DIR [--ref REF_DIR]            one-chunk sample sets (scripts/eval/sample_sets.py)
  python scripts/eval/report.py rollouts SCORE_DIR [--ref REF_DIR]      rollouts (scripts/eval/score_rollouts.py)

View groups: ext1, ext2, wrist, ext (the two exterior cameras: per-frame metrics averaged per window, FID / FVD over the
frames of both pooled) and all (the three views averaged per window). Rollout horizons: chunk 0, chunks 1-4, chunks 5-9
and all chunks.

Means carry a 95 % window-bootstrap interval. Paired differences (run - ref) carry 95 % bootstrap intervals over windows
and over episodes (whole episodes resampled; the windows of the draw come from fewer episodes than windows). FID and FVD
differences resample the same windows in both runs (100 resamples). Writes report[_vs_<ref>].json and .md in the run
directory.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dualwm.eval.bootstrap import boot_mean, episode_members, paired_ci, paired_ci_fn, significant   # noqa: E402
from dualwm.eval.metrics import frechet_distance                                                   # noqa: E402

VIEW_GROUPS = {"ext1": ("ext1",), "ext2": ("ext2",), "wrist": ("wrist",), "ext": ("ext1", "ext2"),
               "all": ("ext1", "ext2", "wrist")}
SET_METRICS = ("psnr", "ssim", "lpips", "dists", "sharp")
ROLL_METRICS = ("psnr", "ssim", "lpips", "dists")
CHUNK_GROUPS = {"c0": (0,), "c1-4": (1, 2, 3, 4), "c5-9": (5, 6, 7, 8, 9), "all": tuple(range(10))}
HIGHER = ("psnr", "ssim")


def _fmt(x, nd=4):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _pfmt(p, nd=4):
    if p is None:
        return "—"
    s = f"{p['diff']:+.{nd}f} [{p['ci_window'][0]:+.{nd}f}, {p['ci_window'][1]:+.{nd}f}]"
    if p.get("ci_episode"):
        s += f" ep [{p['ci_episode'][0]:+.{nd}f}, {p['ci_episode'][1]:+.{nd}f}]" + ("†" if significant(p["ci_episode"]) else "")
    return s


# ------------------------------------------------------------------------------------------------ one-chunk sets
def load_sets(d):
    rows = {}
    for f in sorted(glob.glob(os.path.join(d, "rows_shard*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            rows[int(r["sample_id"])] = r
    if not rows:
        raise SystemExit(f"no rows_shard*.jsonl in {d}")
    return rows


def set_values(rows, m, grp):
    """{window: value of metric m for the view group (views averaged)}"""
    out = {}
    for s, r in rows.items():
        v = [r.get(f"{m}_{x}") for x in VIEW_GROUPS[grp]]
        v = [x for x in v if x is not None and np.isfinite(x)]
        if v:
            out[s] = float(np.mean(v))
    return out


def report_sets(a):
    rows = load_sets(a.run)
    J = {"run": a.run, "windows": len(rows), "means": {}, "paired": {}}
    L = [f"# One-chunk sample sets: {a.run}", "", f"{len(rows)} windows", "",
         "| metric | " + " | ".join(VIEW_GROUPS) + " |", "|---" * (len(VIEW_GROUPS) + 1) + "|"]
    for m in SET_METRICS:
        cells = []
        for g in VIEW_GROUPS:
            t = boot_mean(list(set_values(rows, m, g).values()))
            J["means"].setdefault(m, {})[g] = list(t)
            cells.append(f"{_fmt(t[0], 2 if m == 'psnr' else 4)} [{_fmt(t[1], 2 if m == 'psnr' else 4)}, "
                         f"{_fmt(t[2], 2 if m == 'psnr' else 4)}]")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    if a.ref:
        ref = load_sets(a.ref)
        common = sorted(set(rows) & set(ref))
        members = episode_members([rows[s]["episode_id"] for s in common])
        L += ["", f"## paired: run - ref ({a.ref}), {len(common)} windows; † = the episode interval excludes zero", "",
              "| metric | " + " | ".join(VIEW_GROUPS) + " |", "|---" * (len(VIEW_GROUPS) + 1) + "|"]
        for m in SET_METRICS:
            cells = []
            for g in VIEW_GROUPS:
                A, B = set_values(rows, m, g), set_values(ref, m, g)
                d = [A[s] - B[s] for s in common]
                p = paired_ci(d, members)
                J["paired"].setdefault(m, {})[g] = p
                cells.append(_pfmt(p, 2 if m == "psnr" else 4))
            L.append(f"| {m} | " + " | ".join(cells) + " |")
    _write(a, J, L)


# ------------------------------------------------------------------------------------------------ rollouts
def load_scores(d):
    import pandas as pd
    fr = sorted(glob.glob(os.path.join(d, "shards", "rows_*.csv")))
    if not fr:
        raise SystemExit(f"no shards/rows_*.csv in {d}")
    rows = pd.concat([pd.read_csv(f) for f in fr], ignore_index=True)
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(d, "shards", "feats_*.npz")))]
    feats = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    for k in ("inc_g", "inc_r", "i3d_g", "i3d_r"):
        if k in feats:
            feats[k] = feats[k].astype(np.float32)
    return rows, feats


def roll_values(rows, m, grp, cg):
    """{window: metric averaged over the frames of the chunk group, per view, then over the group's views}"""
    sel = rows[rows.view.isin(VIEW_GROUPS[grp]) & rows.chunk.isin(CHUNK_GROUPS[cg])]
    s = sel.groupby(["sample", "view"])[m].mean().groupby("sample").mean().dropna()
    return {int(k): float(v) for k, v in s.items()}


def _vidx(grp):
    return [("ext1", "ext2", "wrist").index(v) for v in VIEW_GROUPS[grp]]


FD_DEVICE = "cpu"


def _fd_fn(F, kind, vs, frames=None):
    """statistic on resampled windows w: the Frechet distance of the generated vs real features of those windows"""
    g, r = F[f"{kind}_g"][:, vs], F[f"{kind}_r"][:, vs]                    # (W, nv, T or S, D)
    if frames is not None:
        g, r = g[:, :, frames], r[:, :, frames]
    D = g.shape[-1]
    return lambda w: frechet_distance(g[w].reshape(-1, D), r[w].reshape(-1, D), FD_DEVICE)


def report_rollouts(a):
    from dualwm.eval.metrics import chunk_of
    rows, F = load_scores(a.run)
    W, T = len(F["ids"]), F["inc_g"].shape[2]
    J = {"run": a.run, "windows": int(W), "frames": int(T), "means": {}, "fid": {}, "fvd": {}, "paired": {}}
    L = [f"# Rollouts: {a.run}", "", f"{W} windows x {T} generated frames per view", ""]
    for m in ROLL_METRICS:
        L += [f"## {m}", "", "| view | " + " | ".join(CHUNK_GROUPS) + " |", "|---" * (len(CHUNK_GROUPS) + 1) + "|"]
        for g in VIEW_GROUPS:
            cells = []
            for cg in CHUNK_GROUPS:
                t = boot_mean(list(roll_values(rows, m, g, cg).values()), n=2000)
                J["means"].setdefault(m, {}).setdefault(g, {})[cg] = list(t)
                cells.append(_fmt(t[0], 2 if m == "psnr" else 4))
            L.append(f"| {g} | " + " | ".join(cells) + " |")
        L.append("")
    frames = {cg: [t for t in range(T) if chunk_of(t + 1) in cs] for cg, cs in CHUNK_GROUPS.items()}
    L += ["## FID (Inception) and FVD (I3D, clips of frames 1-16 and 25-40)", "",
          "| view | FID " + " | FID ".join(CHUNK_GROUPS) + " | FVD |", "|---" * (len(CHUNK_GROUPS) + 2) + "|"]
    for g in ("ext1", "ext2", "wrist", "ext"):
        vs = _vidx(g)
        cells = []
        for cg, fs in frames.items():
            n = W * len(vs) * len(fs)
            f0 = _fd_fn(F, "inc", vs, fs)(np.arange(W)) if n >= F["inc_g"].shape[-1] else float("nan")
            J["fid"].setdefault(g, {})[cg] = f0
            cells.append(_fmt(f0, 2))
        fv = _fd_fn(F, "i3d", vs)(np.arange(W)) if "i3d_g" in F else float("nan")
        J["fvd"][g] = fv
        L.append(f"| {g} | " + " | ".join(cells) + f" | {_fmt(fv, 1)} |")
    if a.ref:
        R, RF = load_scores(a.ref)
        common = sorted(set(F["ids"].tolist()) & set(RF["ids"].tolist()))
        ia = np.array([int(np.where(F["ids"] == s)[0][0]) for s in common])
        ib = np.array([int(np.where(RF["ids"] == s)[0][0]) for s in common])
        members = episode_members(F["episodes"][ia]) if "episodes" in F else None
        L += ["", f"## paired: run - ref ({a.ref}), {len(common)} windows; † = the episode interval excludes zero", "",
              "| metric | view | " + " | ".join(CHUNK_GROUPS) + " |", "|---" * (len(CHUNK_GROUPS) + 2) + "|"]
        for m in ROLL_METRICS:
            for g in VIEW_GROUPS:
                cells = []
                for cg in CHUNK_GROUPS:
                    A, B = roll_values(rows, m, g, cg), roll_values(R, m, g, cg)
                    d = [A[s] - B[s] for s in common if s in A and s in B]          # empty: horizon not reached
                    p = paired_ci(d, members if len(d) == len(common) else None)
                    J["paired"].setdefault(m, {}).setdefault(g, {})[cg] = p
                    cells.append(_pfmt(p, 2 if m == "psnr" else 4))
                L.append(f"| {m} | {g} | " + " | ".join(cells) + " |")
        Fa = {k: v[ia] for k, v in F.items() if k.startswith(("inc", "i3d"))}
        Fb = {k: v[ib] for k, v in RF.items() if k.startswith(("inc", "i3d"))}
        for kind, name in (("i3d", "fvd"), ("inc", "fid")):
            if f"{kind}_g" not in Fa or f"{kind}_g" not in Fb:
                continue
            for g in ("ext1", "ext2", "wrist", "ext"):
                vs = _vidx(g)
                p = paired_ci_fn(_fd_fn(Fa, kind, vs), _fd_fn(Fb, kind, vs), len(common), members, n=a.n_boot_fd)
                J["paired"].setdefault(name, {})[g] = p
                L.append(f"| {name.upper()} | {g} | all chunks: {_pfmt(p, 2)} |")
    _write(a, J, L)


def _write(a, J, L):
    base = os.path.join(a.run, "report" + ("_vs_" + os.path.basename(os.path.normpath(a.ref)) if a.ref else ""))
    with open(base + ".json", "w") as f:
        json.dump(J, f, indent=1)
    with open(base + ".md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["sets", "rollouts"])
    ap.add_argument("run")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--n_boot_fd", type=int, default=100, help="resamples for the FID / FVD intervals")
    ap.add_argument("--fd_device", default="cpu", help="device of the Frechet distances (cuda is faster)")
    a = ap.parse_args()
    global FD_DEVICE
    FD_DEVICE = a.fd_device
    (report_sets if a.kind == "sets" else report_rollouts)(a)


if __name__ == "__main__":
    main()
