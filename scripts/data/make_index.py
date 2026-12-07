"""Step 1 of the data pipeline: index the raw DROID episodes and split them into training and validation.

Input: the raw DROID release (v1.0.1, https://droid-dataset.github.io), laid out as
    <root>/<LAB>/{success,failure}/<DATE>/<TIMESTAMP>/{metadata_<UUID>.json, trajectory.h5, recordings/MP4/<serial>.mp4}
with aggregated-annotations-030724.json (the language annotations) at <root>.

Rule (deterministic):
  - an episode is a directory with a metadata file (with its uuid), trajectory.h5 and the MP4 of each of the three
    cameras named in the metadata (ext1_cam_serial, ext2_cam_serial, wrist_cam_serial)
  - episode ids are 0, 1, ... in the order of (uuid, directory relative to <root>); a few uuids occur in two directories
  - split: validation if int(md5(uuid), 16) % 100 == 99, else training
  - instructions: language_instruction1..3 of the aggregated annotations, else the metadata's current_task, else ""

Output: a JSONL index, one row per episode: episode_id, uuid, split, raw_dir, h5, mp4 {ext1, ext2, wrist}, texts.

    python scripts/data/make_index.py --droid_root /data/droid_raw/1.0.1 --out data/droid_index.jsonl
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from multiprocessing import Pool

LABS = ("AUTOLab", "CLVR", "GuptaLab", "ILIAD", "IPRL", "IRIS", "PennPAL", "RAD", "RAIL", "REAL", "RPL", "TRI", "WEIRD")
ROLES = ("ext1", "ext2", "wrist")          # view order in the latent: 0 = ext1, 1 = ext2, 2 = wrist


def read_episode(ep_dir: str):
    """-> (row without id / split / texts, None) or (None, reason)."""
    metas = sorted(glob.glob(os.path.join(ep_dir, "metadata_*.json")))
    if not metas:
        return None, "no_metadata"
    try:
        with open(metas[0]) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return None, "bad_metadata"
    uuid = meta.get("uuid")
    if not uuid:
        return None, "no_uuid"
    h5 = os.path.join(ep_dir, "trajectory.h5")
    if not os.path.isfile(h5):
        return None, "no_trajectory_h5"
    mp4 = {}
    for role in ROLES:
        serial = meta.get(f"{role}_cam_serial")
        p = os.path.join(ep_dir, "recordings", "MP4", f"{serial}.mp4")
        if not serial or not os.path.isfile(p):
            return None, f"no_mp4_{role}"
        mp4[role] = p
    return {"uuid": uuid, "raw_dir": ep_dir, "h5": h5, "mp4": mp4, "current_task": meta.get("current_task", "")}, None


def discover(root):
    out = []
    for lab in LABS:
        for status in ("success", "failure"):
            d = os.path.join(root, lab, status)
            if not os.path.isdir(d):
                continue
            for date in sorted(os.listdir(d)):
                dd = os.path.join(d, date)
                if os.path.isdir(dd):
                    out += [os.path.join(dd, t) for t in sorted(os.listdir(dd)) if os.path.isdir(os.path.join(dd, t))]
    return out


def split_of(uuid: str, val_every: int = 100) -> str:
    return "val" if int(hashlib.md5(uuid.encode()).hexdigest(), 16) % val_every == val_every - 1 else "train"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--droid_root", required=True, help="the raw DROID release (v1.0.1)")
    p.add_argument("--out", required=True)
    p.add_argument("--val_every", type=int, default=100)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    root = os.path.abspath(a.droid_root)
    with open(os.path.join(root, "aggregated-annotations-030724.json")) as f:
        ann = json.load(f)
    with Pool(a.workers) as pool:
        found = pool.map(read_episode, discover(root), chunksize=64)
    good = sorted((r for r, _ in found if r is not None), key=lambda r: (r["uuid"], os.path.relpath(r["raw_dir"], root)))
    reasons = {}
    for r, why in found:
        if r is None:
            reasons[why] = reasons.get(why, 0) + 1
    rows = []
    for i, r in enumerate(good):
        lang = ann.get(r["uuid"], {})
        texts = [lang[k] for k in ("language_instruction1", "language_instruction2", "language_instruction3")
                 if lang.get(k)] or ([r["current_task"]] if r["current_task"] else [""])
        rows.append({"episode_id": i, "uuid": r["uuid"], "split": split_of(r["uuid"], a.val_every),
                     "raw_dir": r["raw_dir"], "h5": r["h5"], "mp4": r["mp4"], "texts": texts})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_val = sum(r["split"] == "val" for r in rows)
    print(f"[index] {len(rows)} episodes ({len(rows) - n_val} train, {n_val} val) -> {a.out}; skipped {reasons}")


if __name__ == "__main__":
    main()
