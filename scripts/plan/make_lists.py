"""Build the window lists of the offline planning protocol, deterministically, as the paper's runs used them.

Sets (one JSON-lines file each, written to --out):
  droid_cloth.jsonl     110 windows, 2 per episode, from 55 hand-picked held-out DROID episodes with cloth: wiping,
                        folding, cloth moved as an object (the table CLOTH below, with the RoboInter span of the cloth
                        part where it exists); one chunk (3 action steps of 4 frames at 15 Hz)
  droid_subtasks.jsonl  27 RoboInter subtasks (pick, place, transfer 8 each, push 3) of held-out DROID episodes, 2 to 6
                        chunks each, start = the subtask's start, goal = 4 H frames (5 Hz) later
  droid_other.jsonl     110 windows, 2 per episode, from 55 held-out DROID episodes drawn uniformly (no hand curation)
                        from the successful episodes that are in neither set above and whose instruction (and RoboInter
                        subtask texts) match none of the cloth keywords
  lab.jsonl             64 windows of the lab set released with JEPA-WMs (Terver et al. 2025), drawn as that code base's
                        sampler draws them: a file uniformly, then a start frame uniformly, goal = start + 3 x 8 frames

Inputs:
  --droid_raw     the raw DROID release (1.0.1): <lab>/{success,failure}/<date>/<time>/{metadata_<uuid>.json,
                  trajectory.h5, recordings/MP4/<serial>.mp4}, and aggregated-annotations-030724.json at its root
  --index         the episode index of the data pipeline (scripts/data/make_index.py): one JSON line per episode with
                  its id (episode_id / traj_id), uuid, split and directory. Episode ids name the files and order the
                  draws, so the lists match the paper's only with the paper's index.
  --val_sample    val_sample.json of the data pipeline (the held-out window starts): a subtask is eligible only if its
                  start frame starts a window, and its goal must lie within the episode's windows
  --robointer     the RoboInter release: Annotation_raw/droid_annotation.pkl (about 21 GB, loaded once),
                  RoboInter_Data_Qsheet.json, RoboInter_Data_RawPath_Qmapping.json
  --jepa_wms_data the lab set's root (the directory holding franka_custom/)

  python scripts/plan/make_lists.py --droid_raw /data/droid_raw/1.0.1 --index data/droid_index.jsonl \
      --val_sample data/droid_meta/val_sample.json --robointer /data/RoboInter-Data --jepa_wms_data /data/jepa_wms \
      --out data/planning_lists --ffmpeg $(which ffmpeg)
Then build the episode files with scripts/plan/build_planning_set.py. docs/PLANNING.md lists the SHA-256 of the four files.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import pickle
import re

import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

CAMS = {"exterior_image_1_left": "ext1", "exterior_image_2_left": "ext2", "wrist_image_left": "wrist"}
N_CTX, CTX_RAW = 7, 12
STEP = 4                          # raw frames (15 Hz) per action step: 0.27 s
CLIP, GOAL = 8 * STEP, 3 * STEP   # room kept after a start (the longest clip the lab-set loader reads); goal offset

# The cloth set: DROID episode id -> (group, the RoboInter span of the cloth part in 5 Hz frames, or None = the whole
# episode). Chosen by hand from the 74 successful held-out episodes whose instructions or RoboInter subtask texts match
# CLOTH_KEYWORDS (dropped: tissues or papers into bins, objects merely lying on a towel, drawers, hangers, mixed
# multi-step episodes). The uuids guard against an index whose ids differ from the paper's.
CLOTH = {
    15441: ("wipe", (5, 70)), 21439: ("wipe", (36, 146)), 31840: ("wipe", (40, 95)), 31847: ("wipe", (18, 149)),
    31869: ("wipe", (0, 117)), 31914: ("wipe", None), 42539: ("wipe", None), 42843: ("wipe", (27, 157)),
    42918: ("wipe", None), 46203: ("wipe", (68, 88)), 46740: ("wipe", None), 52133: ("wipe", (0, 113)),
    53316: ("wipe", None), 54366: ("wipe", None), 69350: ("wipe", (26, 82)), 69597: ("wipe", None),
    69650: ("wipe", (32, 86)), 70326: ("wipe", (95, 190)), 72032: ("wipe", (7, 97)),
    1754: ("fold", None), 8985: ("fold", None), 28878: ("fold", None), 32143: ("fold", None), 32480: ("fold", None),
    35344: ("fold", (7, 46)), 36804: ("fold", None), 36881: ("fold", None), 43219: ("fold", None),
    44072: ("fold", (48, 98)), 44445: ("fold", None), 44606: ("fold", (0, 140)), 61064: ("fold", (0, 143)),
    61537: ("fold", (0, 120)), 61631: ("fold", (33, 102)), 62817: ("fold", (65, 123)), 65929: ("fold", (0, 66)),
    67204: ("fold", (60, 105)),
    9134: ("cloth_move", None), 14158: ("cloth_move", None), 15110: ("cloth_move", (8, 66)),
    15118: ("cloth_move", None), 15135: ("cloth_move", (7, 47)), 15192: ("cloth_move", (7, 44)),
    24269: ("cloth_move", (0, 85)), 32377: ("cloth_move", None), 34079: ("cloth_move", (4, 67)),
    35853: ("cloth_move", None), 36735: ("cloth_move", None), 43525: ("cloth_move", (13, 57)),
    43583: ("cloth_move", None), 43605: ("cloth_move", None), 48098: ("cloth_move", (0, 73)),
    50345: ("cloth_move", (0, 95)), 62173: ("cloth_move", (0, 58)), 66403: ("cloth_move", (12, 113)),
}
CLOTH_KEYWORDS = re.compile(r"wip|cloth|towel|fold|napkin|\brag\b|sponge|scrub|fabric|tissue|dust|duster|paper towel", re.I)
VERBS = [("open_close", r"open|close|shut"), ("pour", r"pour"), ("stack", r"stack|unstack"),
         ("pick_place", r"put|place|move|transfer|drop|insert|hang|set|bring|pick|lift|grab|take|remove|get|lay"),
         ("push_pull_turn", r"push|pull|slide|press|turn|rotate|flip|twist|switch|unplug|plug|knock|tilt|roll")]
LAB_FILES = ["pick/liftcup_v0/run_0001", "pick/pickandplaceredcube_v0/run_0001", "pick/pickcube_v0/run_0001",
             "pick/pickpen_v0/run_0001", "pick/pickupcup_v0/run_0001", "pick/reachcup_v0/run_0001",
             "pick/reachliftcup_v0/run_0001", "pick/reachliftcup_v1/run_0001", "push/brownboxpush_v0/run_0001",
             "push/push_various_objects/blue_bowl", "push/push_various_objects/blue_box", "push/push_various_objects/cap",
             "push/push_various_objects/pengiun_plush", "folding/foldjacketsleeve_v0/run_0001",
             "folding/foldjacketsleeve_v1/run_0001"]


# ---------------------------------------------------------------------------------------------------- DROID episodes
def poses_to_diffs(P):
    """(T, 7) [xyz, euler xyz, gripper] -> (T - 1, 7) per-step deltas (the rotation as Euler xyz of R_{t+1} R_t^T)."""
    xyz = P[1:, :3] - P[:-1, :3]
    m = [R.from_euler("xyz", t).as_matrix() for t in P[:, 3:6]]
    ang = np.stack([R.from_matrix(m[t + 1] @ m[t].T).as_euler("xyz") for t in range(len(m) - 1)])
    return np.concatenate([xyz, ang, P[1:, 6:] - P[:-1, 6:]], 1)


class Droid:
    def __init__(self, raw_root, index_path, annotations=None):
        self.root = raw_root
        self.rows = {}
        for line in open(index_path):
            r = json.loads(line)
            if "_meta" in r:
                continue
            eid = int(r.get("episode_id", r.get("traj_id")))
            d = r.get("raw_dir") or r.get("path")
            rel = d if not os.path.isabs(d) else os.path.relpath(d, raw_root)
            self.rows[eid] = dict(id=eid, uuid=r.get("uuid", r.get("episode_uuid")), split=r["split"], rel=rel)
        ann = annotations or os.path.join(raw_root, "aggregated-annotations-030724.json")
        self.ann = json.load(open(ann))
        self._meta = {}

    def meta(self, eid):
        if eid not in self._meta:
            d = os.path.join(self.root, self.rows[eid]["rel"])
            m = json.load(open(glob.glob(os.path.join(d, "metadata_*.json"))[0]))
            e = self.ann.get(m["uuid"], {})
            li = [e[k] for k in ("language_instruction1", "language_instruction2", "language_instruction3")
                  if k in e and e[k]]
            mp4 = {v: os.path.join(d, "recordings", "MP4", f"{m.get(f'{v}_cam_serial')}.mp4") for v in CAMS.values()}
            left = os.path.basename(m["left_mp4_path"]).split(".")[0]
            self._meta[eid] = dict(dir=d, uuid=m["uuid"], success=bool(m.get("success", False)), lab=m.get("lab"),
                                   current_task=m.get("current_task", ""), language=li, mp4=mp4,
                                   cams_ok=all(m.get(f"{v}_cam_serial") and os.path.isfile(p) for v, p in mp4.items()),
                                   left_cam="ext1" if left == str(m["ext1_cam_serial"]) else "ext2")
        return self._meta[eid]

    def states(self, eid):
        with h5py.File(os.path.join(self.meta(eid)["dir"], "trajectory.h5")) as f:
            rs = f["observation/robot_state"]
            return np.asarray(rs["cartesian_position"], np.float64), np.asarray(rs["gripper_position"], np.float64)

    def length(self, eid):
        """N = min(trajectory, every camera's video)."""
        import mediapy
        n = [len(self.states(eid)[0])]
        for p in self.meta(eid)["mp4"].values():
            with mediapy.VideoReader(p) as r:
                n.append(int(r.num_images))
        return min(n)

    def public(self, eid):
        m = self.meta(eid)
        return dict(droid_dir=self.rows[eid]["rel"], droid_uuid=m["uuid"], left_cam=m["left_cam"])


def diffs_at(droid, eid, N, frames):
    cart, grip = droid.states(eid)
    S = np.concatenate([cart[:N], grip[:N, None]], 1)
    return poses_to_diffs(S[frames]).tolist()


def cloth_set(droid, seed=0, per_ep=2):
    rng = np.random.RandomState(seed)
    rows = []
    for tid in sorted(CLOTH):
        grp, span = CLOTH[tid]
        m = droid.meta(tid)
        assert droid.rows[tid]["split"] == "val" and m["success"], tid
        N = droid.length(tid)
        lo = 0 if span is None else 3 * span[0]
        hi_goal = N - 1 if span is None else min(N - 1, 3 * span[1])
        hi = min(hi_goal - GOAL, N - CLIP - 1)
        draws = [int(rng.randint(lo, hi + 1)) if hi >= lo else None for _ in range(per_ep)]
        if hi < lo:
            continue
        instr = (m["language"] or [""])[0].strip()
        for s in draws:
            fr = [s + STEP * k for k in range(GOAL // STEP + 1)]
            rows.append(dict(i=len(rows), path=f"franka_custom/data/droid_cloth/{grp}/t{tid}/episode.h5", start=s,
                             frames=fr, T=N, cams=list(CAMS), traj_id=tid, group=grp, step_raw=STEP,
                             span_raw=[lo, hi_goal], instruction=instr, gt_actions=diffs_at(droid, tid, N, fr),
                             **droid.public(tid)))
    return rows


# ---------------------------------------------------------------------------------------------------- RoboInter
def robointer_segments(droid, ri_root, val_sample):
    """RoboInter subtask segments of the held-out episodes (primary-quality language and skill annotations, skill not
    'manipulate', not 'empty space', at least 4 frames at 5 Hz), in the annotation file's order."""
    qmap = json.load(open(os.path.join(ri_root, "RoboInter_Data_RawPath_Qmapping.json")))
    Q = json.load(open(os.path.join(ri_root, "RoboInter_Data_Qsheet.json")))
    by_dir = {k.split("r2d2-data-full/")[1].rsplit("/trajectory.h5", 1)[0]: v for k, v in qmap.items()
              if "r2d2-data-full/" in k}
    ids = {}
    for eid, r in droid.rows.items():
        if r["split"] != "val":
            continue
        views = {v["view"]: v for v in by_dir.get(r["rel"], [])}          # one entry per view name
        for v in views.values():
            if v["view"].startswith("exterior"):
                ids[v["id"]] = eid
    vs = json.load(open(val_sample))
    start_idx = {(int(s["episode_id"]), int(s["frame_ids"][0])): i for i, s in enumerate(vs)}
    last = collections.defaultdict(int)
    for s in vs:
        last[int(s["episode_id"])] = max(last[int(s["episode_id"])], int(s["frame_ids"][0]))
    with open(os.path.join(ri_root, "Annotation_raw", "droid_annotation.pkl"), "rb") as f:
        A = pickle.load(f)
    entries = [(k, A[k]) for k in A.keys() if k in ids]
    del A
    qget = lambda vid, k: (Q.get(vid) or {}).get(k)
    segs = []
    for vid, e in entries:
        if not vid.endswith("exterior_image_1_left"):
            continue
        tid = ids[vid]
        L = e.get("all_language") or {}
        if not (qget(vid, "Q_substask") == "Primary" and qget(vid, "Q_primitive_skill") == "Primary"
                and L.get("instruction") not in (None, "invalid") and L.get("time_clip")):
            continue
        for (a, b), txt, sk in zip(L["time_clip"], L.get("task_steps") or [], L.get("action_steps") or []):
            if sk in ("manipulate", None) or "empty space" in (txt or ""):
                continue
            s5, e5 = int(np.ceil(a / 3)), int(b // 3)
            if e5 - s5 < 4:
                continue
            segs.append(dict(traj=tid, skill=sk, text=txt, instruction=L.get("instruction"), s5=s5, e5=e5,
                             chunks=int(np.ceil((e5 - s5) / 4)), idx=start_idx.get((tid, s5))))
    return segs, last


def subtask_windows(segs, last, seed=42, per_skill=8):
    """8 subtasks per skill (pick, place, transfer, push) of 2 to 6 chunks whose start starts a held-out window and whose
    goal lies within the episode's windows."""
    rng = np.random.default_rng(seed)
    out = []
    for sk in ("pick", "place", "transfer", "push"):
        c = [dict(s, H=int(s["chunks"])) for s in segs if s["skill"] == sk and s["idx"] is not None
             and 2 <= s["chunks"] <= 6 and s["s5"] + 4 * s["chunks"] <= last[s["traj"]] + 4]
        out += [c[i] for i in rng.permutation(len(c))[:per_skill]]
    return out


def subtask_set(droid, W):
    rows, paths = [], {}
    for i, w in enumerate(W):
        tid, H = int(w["traj"]), int(w["H"])
        n, s = 3 * H, 3 * int(w["s5"])
        fr = [s + STEP * k for k in range(n + 1)]
        assert droid.rows[tid]["split"] == "val", tid
        paths.setdefault(tid, f"franka_custom/data/droid_robointer/{w['skill']}/t{tid}/episode.h5")
        rows.append(dict(i=i, path=paths[tid], start=s, frames=fr, traj_id=tid, group=w["skill"], skill=w["skill"],
                         H_chunks=H, n_steps=n, step_raw=STEP, s5=int(w["s5"]), e5=int(w["e5"]),
                         instruction=w.get("text") or w.get("instruction", ""), task_instruction=w.get("instruction", ""),
                         robointer_idx=w.get("idx")))
    for tid in dict.fromkeys(r["traj_id"] for r in rows):
        N = droid.length(tid)
        for r in rows:
            if r["traj_id"] == tid:
                assert r["frames"][-1] < N, (tid, r["frames"][-1], N)
                r["T"] = N
                r["cams"] = list(CAMS)
                r["gt_actions"] = diffs_at(droid, tid, N, r["frames"])
                r.update(droid.public(tid))
    return rows


# ---------------------------------------------------------------------------------------------------- other tasks
def category(text):
    """The category of the instruction's first verb (by position); 'other' if none (reporting only)."""
    best = (len(text) + 1, "other")
    for name, pat in VERBS:
        m = re.search(rf"\b({pat})", text.lower())
        if m and m.start() < best[0]:
            best = (m.start(), name)
    return best[1]


def other_set(droid, segs, sub_rows, seed=2027, n_ep=55, per_ep=2):
    seg_text = collections.defaultdict(list)
    for s in segs:
        seg_text[s["traj"]].append(s["text"])
    ri_eps = {r["traj_id"] for r in sub_rows}
    cand = []
    for eid in sorted(droid.rows):
        if droid.rows[eid]["split"] != "val" or eid in CLOTH or eid in ri_eps:
            continue
        m = droid.meta(eid)
        if not m["success"]:
            continue
        li = [s.strip() for s in m["language"] if s and s.strip()]
        if li:
            instr, texts, src = li[0], li, "language_instructions"
        else:
            ct = (m["current_task"] or "").strip()
            instr, texts, src = ct, ([ct] if ct else []), "current_task"
        if CLOTH_KEYWORDS.search(" | ".join(texts)) or any(CLOTH_KEYWORDS.search(t) for t in seg_text.get(eid, [])):
            continue
        if not m["cams_ok"]:
            continue
        cand.append(dict(id=eid, instr=instr, src=src))
    rng = np.random.RandomState(seed)
    sel = []
    for j in rng.permutation(len(cand)):                 # the first n_ep usable episodes of a uniform permutation
        c = cand[int(j)]
        try:
            N = droid.length(c["id"])
        except Exception as e:                           # noqa: BLE001 (unreadable video)
            print(f"[other] skip {c['id']}: {type(e).__name__}: {e}")
            continue
        if N < CLIP + 1:
            continue
        sel.append(dict(c, N=N))
        if len(sel) == n_ep:
            break
    assert len(sel) == n_ep, f"only {len(sel)} usable episodes"
    sel.sort(key=lambda c: c["id"])
    rows = []
    for c in sel:
        eid, N = c["id"], c["N"]
        lo, hi_goal = 0, N - 1
        hi = min(hi_goal - GOAL, N - CLIP - 1)
        draws = [int(rng.randint(lo, hi + 1)) for _ in range(per_ep)]
        grp = category(c["instr"])
        for s in draws:
            fr = [s + STEP * k for k in range(GOAL // STEP + 1)]
            rows.append(dict(i=len(rows), path=f"franka_custom/data/droid_other/{grp}/t{eid}/episode.h5", start=s,
                             frames=fr, T=N, cams=list(CAMS), traj_id=eid, group=grp, step_raw=STEP,
                             span_raw=[lo, hi_goal], instruction=c["instr"], instruction_source=c["src"],
                             left_cam=droid.meta(eid)["left_cam"], lab=droid.meta(eid)["lab"] or "",
                             gt_actions=diffs_at(droid, eid, N, fr),
                             droid_dir=droid.rows[eid]["rel"], droid_uuid=droid.meta(eid)["uuid"]))
    return rows


# ---------------------------------------------------------------------------------------------------- lab set
def lab_set(root, n=64, seed=0, step=8):
    info = []
    for f in LAB_FILES:
        rel = f"franka_custom/data/{f}/episode.h5"
        with h5py.File(os.path.join(root, rel)) as h:
            o = h["episode_data/observation"]
            S = np.concatenate([np.asarray(o["cartesian_position"]), np.asarray(o["gripper_position"])[:, None]], 1)
            cams = [k for k in o if "image" in k]
        if len(S) >= 8 * step + 1:                       # room for the longest clip the lab-set loader reads
            info.append((rel, S, cams))
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(n):
        rel, S, cams = info[rng.randint(len(info))]
        s = int(rng.randint(0, len(S) - 8 * step))
        fr = [s + step * k for k in range(4)]
        rows.append(dict(i=i, path=rel, start=s, frames=fr, T=len(S), cams=cams, gt_actions=poses_to_diffs(S[fr]).tolist()))
    return rows


def write(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{os.path.basename(path)}: {len(rows)} windows, sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--sets", default="cloth,subtasks,other,lab")
    p.add_argument("--droid_raw"); p.add_argument("--index"); p.add_argument("--annotations", default=None)
    p.add_argument("--val_sample"); p.add_argument("--robointer"); p.add_argument("--jepa_wms_data")
    p.add_argument("--ffmpeg", default=None, help="ffmpeg binary for mediapy (default: on PATH)")
    a = p.parse_args()
    sets = a.sets.split(",")
    os.makedirs(a.out, exist_ok=True)
    if a.ffmpeg:
        import mediapy
        mediapy.set_ffmpeg(a.ffmpeg)
    if {"cloth", "subtasks", "other"} & set(sets):
        droid = Droid(a.droid_raw, a.index, a.annotations)
        if "cloth" in sets:
            write(cloth_set(droid), os.path.join(a.out, "droid_cloth.jsonl"))
        if {"subtasks", "other"} & set(sets):
            segs, last = robointer_segments(droid, a.robointer, a.val_sample)
            sub = subtask_set(droid, subtask_windows(segs, last))
            if "subtasks" in sets:
                write(sub, os.path.join(a.out, "droid_subtasks.jsonl"))
            if "other" in sets:
                write(other_set(droid, segs, sub), os.path.join(a.out, "droid_other.jsonl"))
    if "lab" in sets:
        write(lab_set(a.jepa_wms_data), os.path.join(a.out, "lab.jsonl"))


if __name__ == "__main__":
    main()
