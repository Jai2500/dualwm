"""Summarize offline planning runs: mean action error E (cm) with standard errors over windows and over episodes (the
per-episode means; each DROID episode contributes two windows to the one-chunk sets), the no-motion baseline, and
paired differences to a reference run on the windows both have.

  python scripts/plan/summarize.py runs/plan/cloth_3v runs/plan/cloth_ext2 --ref runs/plan/cloth_3v
A run directory holds episodes.json, or shard*/episodes.json from sharded runs.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def load(run):
    files = [os.path.join(run, "episodes.json")] if os.path.exists(os.path.join(run, "episodes.json")) else \
        sorted(glob.glob(os.path.join(run, "*", "episodes.json")))
    rows = {}
    for f in files:
        for r in json.load(open(f)):
            rows[int(r["ep"])] = r
    return rows


def stats(vals: dict, episode_of: dict):
    """vals {window: value (m)} -> (mean cm, s.e. over windows cm, s.e. over episodes cm, windows, episodes)."""
    x = np.array(list(vals.values()), np.float64)
    g = defaultdict(list)
    for w, v in vals.items():
        g[episode_of[w]].append(v)
    m = np.array([np.mean(v) for v in g.values()])
    se = lambda a: float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")
    return 100 * float(x.mean()), 100 * se(x), 100 * se(m), len(x), len(m)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--ref", default=None, help="run for paired differences")
    a = p.parse_args()
    runs = {r: load(r) for r in a.runs + ([a.ref] if a.ref and a.ref not in a.runs else [])}
    ep_of = {w: str(r.get("episode", r["path"])) for rows in runs.values() for w, r in rows.items()}
    print(f"{'run':40s} {'windows':>7s} {'episodes':>8s} {'E cm':>7s} {'se win':>7s} {'se ep':>7s}"
          + ("   paired - ref: mean, se ep" if a.ref else ""))
    first = next(iter(runs.values()))
    m, sw, se, n, ne = stats({w: r["E_freeze"] for w, r in first.items()}, ep_of)
    print(f"{'no-motion baseline':40s} {n:7d} {ne:8d} {m:7.2f} {sw:7.2f} {se:7.2f}")
    for name, rows in runs.items():
        m, sw, se, n, ne = stats({w: r["E"] for w, r in rows.items()}, ep_of)
        line = f"{os.path.basename(name.rstrip('/')):40s} {n:7d} {ne:8d} {m:7.2f} {sw:7.2f} {se:7.2f}"
        if a.ref and name != a.ref:
            ref = runs[a.ref]
            ks = sorted(set(rows) & set(ref))
            dm, _, dse, dn, _ = stats({w: rows[w]["E"] - ref[w]["E"] for w in ks}, ep_of)
            line += f"   {dm:+.2f}, {dse:.2f} (n {dn})"
        print(line)


if __name__ == "__main__":
    main()
