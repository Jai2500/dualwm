"""Step 3 of the data pipeline: concatenate the per-episode records into bundles.

episodes/<split>/<ep % 256:03d>/<ep>.pack  ->  bundles/<split>/NNNN.bundle + bundles/<split>/index.json

Episode e goes to bundle e % --bundles. Records are copied byte for byte, so the bundled layout reads exactly as the
per-episode one. Bundles can be built in parallel (--shard_id / --num_shards, each writes its bundles and an index
fragment); --merge_index then writes index.json. Without --shard_id the script does both.

    python scripts/data/pack_bundles.py --root data/droid_packed --split train
    python scripts/data/pack_bundles.py --root data/droid_packed --split val --verify
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from dualwm.data.packed_reader import BundledEpisodeReader, PackedEpisodeReader       # noqa: E402


def list_episodes(root, split):
    return PackedEpisodeReader(root, split).episodes()


def write_bundle(root, split, bid, eps, nbundles):
    d = os.path.join(root, "bundles", split)
    os.makedirs(d, exist_ok=True)
    src = PackedEpisodeReader(root, split)
    entries, cursor = {}, 0
    tmp = os.path.join(d, f"{bid:04d}.bundle.tmp")
    with open(tmp, "wb") as out:
        for ep in eps:
            with open(src.path(ep), "rb") as f:
                rec = f.read()
            out.write(rec)
            entries[str(int(ep))] = [bid, cursor, len(rec)]
            cursor += len(rec)
    os.replace(tmp, os.path.join(d, f"{bid:04d}.bundle"))
    with open(os.path.join(d, f"index.{bid:04d}.json"), "w") as f:
        json.dump({"nbundles": nbundles, "episodes": entries}, f, separators=(",", ":"))
    return cursor


def merge_index(root, split, nbundles):
    d = os.path.join(root, "bundles", split)
    eps = {}
    for fn in sorted(f for f in os.listdir(d) if f.startswith("index.") and f != "index.json"):
        with open(os.path.join(d, fn)) as f:
            eps.update(json.load(f)["episodes"])
    with open(os.path.join(d, "index.json.tmp"), "w") as f:
        json.dump({"nbundles": nbundles, "split": split, "episodes": eps}, f, separators=(",", ":"))
    os.replace(os.path.join(d, "index.json.tmp"), os.path.join(d, "index.json"))
    print(f"[bundles] {split}: {len(eps)} episodes in {d}/index.json")


def verify(root, split, n=25):
    """Every checked episode reads identically from the bundles and from its .pack file."""
    import numpy as np
    b, p = BundledEpisodeReader(root, split, read_mode="whole"), PackedEpisodeReader(root, split, read_mode="whole")
    bad = 0
    for ep in list(b.episodes())[:n]:
        x, y = b.read(ep), p.read(ep)
        same = x.tensors.keys() == y.tensors.keys() and all(np.array_equal(x.tensors[k], y.tensors[k]) for k in x.tensors)
        same = same and {k: v for k, v in x.header.items() if k != "_base"} == \
            {k: v for k, v in y.header.items() if k != "_base"}
        bad += not same
    print(f"[bundles] verify {split}: {'OK' if not bad else f'{bad} mismatches'}")
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--bundles", type=int, default=256)
    p.add_argument("--shard_id", type=int, default=None)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--merge_index", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        raise SystemExit(1 if verify(a.root, a.split) else 0)
    if a.merge_index:
        merge_index(a.root, a.split, a.bundles)
        return
    by_bundle = {}
    for ep in list_episodes(a.root, a.split):
        by_bundle.setdefault(int(ep) % a.bundles, []).append(int(ep))
    shard = 0 if a.shard_id is None else a.shard_id
    mine = sorted(b for b in by_bundle if b % a.num_shards == shard)
    total = sum(write_bundle(a.root, a.split, b, by_bundle[b], a.bundles) for b in mine)
    print(f"[bundles] {a.split}: {len(mine)} bundles, {total / 2**30:.2f} GiB")
    if a.shard_id is None:
        merge_index(a.root, a.split, a.bundles)


if __name__ == "__main__":
    main()
