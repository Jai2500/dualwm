"""The packed latent format (DRPACK01): reader and writer.

One *record* per episode holds the SVD latents of its camera views and the annotation fields the loader needs:

    magic   b"DRPACK01"                   8 bytes
    hlen    uint32 little-endian          4 bytes
    header  JSON, hlen bytes              dtype, tensor shapes and offsets, texts, n_joint, cartesian_position,
                                          gripper_position (the 15 Hz robot states)
    payload the tensors, uncompressed

Tensors are keyed by (modality, cam); DualWM uses ("rgb", 0..2) = ext1, ext2, wrist, each (F, 4, 24, 40) at 5 Hz.
Latents are stored as bfloat16 (the top two bytes of each float32 word, "bf16_u16"): the encoder runs in bfloat16, so
this is lossless. Payloads are frame-major ("fmaj") when all tensors have the same shape: frame i of every tensor is
adjacent, so one window is a single contiguous read.

Two layouts, with byte-identical records:
  bundles/<split>/NNNN.bundle + index.json   (default) records concatenated into ~256 files; index.json maps an
                                             episode id to (bundle, offset, length). Readers keep every bundle open,
                                             so reading a window costs no path lookup.
  episodes/<split>/<ep % 256:03d>/<ep>.pack  one file per episode (written by scripts/data/encode_latents.py, then
                                             concatenated by scripts/data/pack_bundles.py)

Usage:
    reader = BundledEpisodeReader(root, split="train")
    ep = reader.read_with(episode_id, lambda header: frame_ids)   # one read: the header picks the frames
    ep.latent("rgb", cam) -> (len(frame_ids), 4, 24, 40) float32; ep.texts, ep.cartesian, ep.gripper, ep.n_joint
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"DRPACK01"
SHARDS = 256


@dataclass
class PackedEpisode:
    header: dict
    tensors: dict          # (modality, cam) -> np.ndarray (F, C, H, W)

    def latent(self, modality: str, cam: int) -> np.ndarray:
        return self.tensors[(modality, cam)]

    @property
    def num_views(self) -> int:
        return 1 + max(c for _, c in self.tensors)

    @property
    def texts(self) -> list:
        return self.header.get("texts") or []

    @property
    def cartesian(self) -> np.ndarray:
        return np.asarray(self.header["cartesian_position"], dtype=np.float32)

    @property
    def gripper(self) -> np.ndarray:
        return np.asarray(self.header["gripper_position"], dtype=np.float32)

    @property
    def joints(self) -> np.ndarray:
        """(n_joint, 7) joint positions; only in records written with them."""
        return np.asarray(self.header["joint_position"], dtype=np.float32)

    @property
    def n_joint(self) -> int:
        return int(self.header["n_joint"])


# ------------------------------------------------------------------------------------------------------------ writing
def to_store(a: np.ndarray, store_dtype: str = "bf16") -> np.ndarray:
    """float32 -> on-disk array: bf16 keeps the top 2 bytes of each float32 word (lossless for bfloat16 values)."""
    if store_dtype == "bf16":
        return (np.ascontiguousarray(a, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    return np.ascontiguousarray(a, dtype=np.float32)


def build_record(ep: int, tensors: dict, texts: list, cartesian_position: list, gripper_position: list,
                 n_joint: int, extra: dict | None = None, order: str = "fmaj", store_dtype: str = "bf16") -> bytes:
    """One episode's record. tensors {(modality, cam): float32 array (F, C, H, W)} in the order they are given
    (DualWM: ("rgb", 0), ("rgb", 1), ("rgb", 2)); cartesian_position / gripper_position: the 15 Hz robot states
    (lists); extra: more header fields (e.g. joint_position)."""
    parts, offsets, cursor, dtype = [], [], 0, None
    for (modality, cam), t in tensors.items():
        a = to_store(np.asarray(t), store_dtype)
        dtype = a.dtype.str
        offsets.append({"modality": modality, "cam": int(cam), "shape": list(a.shape), "offset": cursor,
                        "frame_bytes": int(a.nbytes // a.shape[0])})
        parts.append(a)
        cursor += a.nbytes
    header = {"ep": int(ep), "dtype": dtype, "tensors": offsets, "texts": list(texts or []), "n_joint": int(n_joint),
              "cartesian_position": cartesian_position, "gripper_position": gripper_position}
    if extra:
        header.update(extra)
    uniform = len({(tuple(o["shape"]), o["frame_bytes"]) for o in offsets}) == 1
    if order == "fmaj" and uniform:
        F, fb = offsets[0]["shape"][0], offsets[0]["frame_bytes"]
        for k, o in enumerate(offsets):
            o["offset"] = k * fb                     # within a frame group
            o["stride"] = len(offsets) * fb
        header["order"] = "fmaj"
        header["n_tensors"] = len(offsets)
        header["frame_group_bytes"] = len(offsets) * fb
        body = [parts[k][i] for i in range(F) for k in range(len(parts))]
    else:
        header["order"] = "tmaj"
        body = parts
    header["encoding"] = "bf16_u16" if store_dtype == "bf16" else "f32"
    hb = json.dumps(header, separators=(",", ":")).encode()
    return b"".join([MAGIC, struct.pack("<I", len(hb)), hb] + [np.ascontiguousarray(a).tobytes(order="C") for a in body])


def episode_path(root: str, split: str, ep: int, shards: int = SHARDS) -> str:
    return os.path.join(root, "episodes", split, f"{int(ep) % shards:03d}", f"{int(ep)}.pack")


def parse_header(buf: bytes, base_offset: int = 0) -> dict:
    """The header of a record that starts at buf[0] (its payload starts at base_offset + 12 + hlen in the file)."""
    if buf[:8] != MAGIC:
        raise ValueError(f"bad magic {buf[:8]!r}")
    hlen = struct.unpack("<I", buf[8:12])[0]
    hdr = json.loads(buf[12:12 + hlen])
    hdr["_base"] = base_offset + 12 + hlen
    return hdr


# ------------------------------------------------------------------------------------------------------------ reading
def _decode(buf_u16_or_f32, hdr):
    """bf16-as-uint16 -> float32, or float32 passed through."""
    if hdr.get("encoding") == "bf16_u16":
        return (buf_u16_or_f32.astype(np.uint32) << 16).view(np.float32)
    return buf_u16_or_f32


def _ids(frame_ids, n):
    """Requested frames, clamped to the last stored frame; None = all."""
    if frame_ids is None:
        return list(range(n))
    return [min(int(i), n - 1) for i in frame_ids]


def _read_frames_pread(fd, hdr, frame_ids, read_mode="span"):
    """The requested frames of every tensor of a record, read from a file descriptor with os.pread.

    fmaj: one read of the frame range [min..max] covering all tensors ("whole": every frame).
    tmaj: one read per tensor ("span"), one per frame ("frames"), or the whole tensor ("whole").
    """
    base = hdr["_base"]
    dt = np.dtype(hdr["dtype"])
    isz = dt.itemsize
    out = {}
    tensors = hdr["tensors"]

    if hdr.get("order") == "fmaj":
        shape = tensors[0]["shape"]
        T = hdr["n_tensors"]
        grp = hdr["frame_group_bytes"]
        ids = _ids(frame_ids, shape[0])
        lo, hi = (0, shape[0] - 1) if read_mode == "whole" else (min(ids), max(ids))
        nrows = hi - lo + 1
        raw = os.pread(fd, nrows * grp, base + lo * grp)
        flat = np.frombuffer(raw, dtype=dt, count=(nrows * grp) // isz).reshape((nrows, T) + tuple(shape[1:]))
        sel = [i - lo for i in ids]
        for k, t in enumerate(tensors):
            out[(t["modality"], t["cam"])] = _decode(flat[sel, k], hdr)
        return PackedEpisode(hdr, out)

    for t in tensors:
        shape, fb = t["shape"], t["frame_bytes"]
        ids = _ids(frame_ids, shape[0])
        lo, hi = min(ids), max(ids)
        if read_mode == "whole":
            lo, hi = 0, shape[0] - 1
        if read_mode == "frames":
            buf = np.empty((len(ids),) + tuple(shape[1:]), dtype=dt)
            for k, i in enumerate(ids):
                raw = os.pread(fd, fb, base + t["offset"] + i * fb)
                buf[k] = np.frombuffer(raw, dtype=dt).reshape(shape[1:])
            out[(t["modality"], t["cam"])] = _decode(buf, hdr)
            continue
        nb = (hi - lo + 1) * fb
        raw = os.pread(fd, nb, base + t["offset"] + lo * fb)
        span = np.frombuffer(raw, dtype=dt, count=nb // isz).reshape((hi - lo + 1,) + tuple(shape[1:]))
        out[(t["modality"], t["cam"])] = _decode(span[[i - lo for i in ids]], hdr)
    return PackedEpisode(hdr, out)


class BundledEpisodeReader:
    """Reads episodes from bundles/<split>/NNNN.bundle via index.json.

    File descriptors are opened lazily and keyed by process id (DataLoader workers fork after the dataset is built), and
    kept open for the life of the worker; all reads use os.pread. Parsed headers are cached up to `header_cache`
    episodes (headers carry the 15 Hz state arrays, tens of KB each).
    """

    def __init__(self, root: str, split: str = "train", read_mode: str = "span", header_cache: int = 64):
        self.root, self.split, self.read_mode = root, split, read_mode
        self._hdr_cap = max(0, int(header_cache))
        self.dir = os.path.join(root, "bundles", split)
        with open(os.path.join(self.dir, "index.json")) as fh:
            idx = json.load(fh)
        self.nbundles = idx["nbundles"]
        self.index = {int(k): tuple(v) for k, v in idx["episodes"].items()}   # ep -> (bundle, offset, length)
        self._fds: dict = {}
        self._fd_pid = None
        self._hdr: dict = {}

    def _fd(self, bid: int) -> int:
        pid = os.getpid()
        if self._fd_pid != pid:          # forked into a worker: drop inherited descriptors
            self._fds = {}
            self._fd_pid = pid
        fd = self._fds.get(bid)
        if fd is None:
            fd = os.open(os.path.join(self.dir, f"{bid:04d}.bundle"), os.O_RDONLY)
            self._fds[bid] = fd
        return fd

    def episodes(self):
        return self.index.keys()

    def prewarm(self):
        """Open every bundle and read its first block (call from the DataLoader's worker_init_fn)."""
        for bid in range(self.nbundles):
            try:
                os.pread(self._fd(bid), 4096, 0)
            except (OSError, FileNotFoundError):
                pass          # bundle ids without a file are fine
        return len(self._fds)

    def header(self, ep: int) -> dict:
        bid, off, _ln = self.index[int(ep)]
        fd = self._fd(bid)
        hdr = self._hdr.get(ep)
        if hdr is None:
            head = os.pread(fd, 12, off)
            if head[:8] != MAGIC:
                raise ValueError(f"episode {ep}: bad magic {head[:8]!r} in bundle {bid} at {off}")
            hlen = struct.unpack("<I", head[8:12])[0]
            hdr = json.loads(os.pread(fd, hlen, off + 12))
            hdr["_base"] = off + 12 + hlen
            if len(self._hdr) < self._hdr_cap:
                self._hdr[ep] = hdr
        return hdr

    def read_with(self, ep: int, frame_ids_fn) -> PackedEpisode:
        """frame_ids_fn(header) -> the frames to read (the window depends on n_joint, which is in the header)."""
        hdr = self.header(ep)
        bid = self.index[int(ep)][0]
        return _read_frames_pread(self._fd(bid), hdr, frame_ids_fn(hdr), self.read_mode)

    def read(self, ep: int, frame_ids=None) -> PackedEpisode:
        return self.read_with(ep, lambda _h: frame_ids)

    def close(self):
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds = {}


class PackedEpisodeReader:
    """Reads one-file-per-episode records (episodes/<split>/<ep % 256:03d>/<ep>.pack)."""

    def __init__(self, root: str, split: str = "train", shards: int = SHARDS, header_cache: int = 4096,
                 read_mode: str = "span"):
        self.root, self.split, self.shards = root, split, shards
        self.read_mode = read_mode
        self._hdr: dict = {}
        self._hdr_cap = header_cache

    def path(self, ep: int) -> str:
        return episode_path(self.root, self.split, ep, self.shards)

    def episodes(self):
        d = os.path.join(self.root, "episodes", self.split)
        return sorted(int(f[:-5]) for sub in os.listdir(d) for f in os.listdir(os.path.join(d, sub))
                      if f.endswith(".pack"))

    def header(self, ep: int, fd: int | None = None) -> dict:
        hdr = self._hdr.get(ep)
        if hdr is not None:
            return hdr
        own = fd is None
        if own:
            fd = os.open(self.path(ep), os.O_RDONLY)
        try:
            head = os.pread(fd, 12, 0)
            if head[:8] != MAGIC:
                raise ValueError(f"episode {ep}: bad magic {head[:8]!r}")
            hlen = struct.unpack("<I", head[8:12])[0]
            hdr = json.loads(os.pread(fd, hlen, 12))
            hdr["_base"] = 12 + hlen
        finally:
            if own:
                os.close(fd)
        if len(self._hdr) < self._hdr_cap:
            self._hdr[ep] = hdr
        return hdr

    def read_with(self, ep: int, frame_ids_fn) -> PackedEpisode:
        fd = os.open(self.path(ep), os.O_RDONLY)
        try:
            hdr = self.header(ep, fd)
            return _read_frames_pread(fd, hdr, frame_ids_fn(hdr), self.read_mode)
        finally:
            os.close(fd)

    def read(self, ep: int, frame_ids=None) -> PackedEpisode:
        return self.read_with(ep, lambda _h: frame_ids)
