# Data

DualWM trains and is evaluated on DROID ([Khazatsky et al., 2024](https://droid-dataset.github.io)), from the
raw release (v1.0.1). The model never sees pixels during training. It reads SVD-VAE latents of the three cameras,
encoded once and stored in a packed format (`dualwm/data/packed_reader.py`). The scripts in `scripts/data/` build that
data from the public release. No data files ship with this repository. The output is what
`dualwm.data.droid.DroidWindows` reads:

```
data/droid_packed/bundles/{train,val}/NNNN.bundle, index.json    packed latents + robot states (about 165 GB)
data/droid_meta/{train,val}_sample.json, stat.json               window lists and action statistics
```

## What you need

| | size |
|---|---|
| Raw DROID v1.0.1: for each episode, `metadata_*.json`, `trajectory.h5` and the three `recordings/MP4/<serial>.mp4` (not the SVO files) | about 1.4 TB (1.25 TB of MP4, 0.11 TB of h5) |
| `aggregated-annotations-030724.json` (language annotations, at the root of the raw release) | 12 MB |
| Stable Video Diffusion's VAE (`stabilityai/stable-video-diffusion-img2vid`, subfolder `vae`) | 0.4 GB |
| Output: packed latents, RGB only, bf16 | about 165 GB |

Most of the encoding time goes to decoding the 1280 x 720 videos (`mediapy`, which needs `ffmpeg` on the path).

## Pipeline

```bash
export DUALWM_SVD_PATH=/path/to/stable-video-diffusion-img2vid   # a local snapshot
RAW=/data/droid_raw/1.0.1

# 1. episode index and train / val split
python scripts/data/make_index.py --droid_root $RAW --out data/droid_index.jsonl

# 2. SVD latents of the three cameras, one record per episode (one process per GPU; resumable)
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i python scripts/data/encode_latents.py --index data/droid_index.jsonl \
      --out data/droid_packed --worker_idx $i --num_workers 8 &
done; wait

# 3. bundles: 256 files per split instead of one file per episode
python scripts/data/pack_bundles.py --root data/droid_packed --split train
python scripts/data/pack_bundles.py --root data/droid_packed --split val
python scripts/data/pack_bundles.py --root data/droid_packed --split val --verify

# 4. window lists and action statistics
python scripts/data/make_meta.py --packed_root data/droid_packed --out data/droid_meta
```

Then train and evaluate with `--packed_root data/droid_packed --meta_dir data/droid_meta`. Step 3 is optional:
without `bundles/`, `DroidWindows` reads the per-episode records (`episodes/<split>/...`) directly, which is slower on
network file systems.

Every step is deterministic. The same raw release gives the same index, split, window lists and statistics, and the
encoder seeds its posterior draws. Encoded latents can still differ in the last bfloat16 bits between GPU models and
library versions.

## What each step does

**Episodes (`make_index.py`).** An episode is a directory of the raw release with a metadata file, `trajectory.h5` and
the MP4 of each of the three cameras named in the metadata. If a directory has several metadata files (DROID has a
few such duplicates, which differ only in the user id), the first in sorted order is used. Episode ids are assigned
in the order of (uuid, directory).

**Split.** An episode is in the validation split if `int(md5(uuid), 16) % 100 == 99`, otherwise in the training
split. This is the paper's rule.

**Cameras.** View 0 is `ext1`, view 1 is `ext2` and view 2 is `wrist`, by the serials in the metadata
(`ext1_cam_serial`, `ext2_cam_serial`, `wrist_cam_serial`). The model stacks the three views along the height:
a frame is 4 x 72 x 40.

**Latents (`encode_latents.py`).** For each camera, the encoder reads `recordings/MP4/<serial>.mp4` (1280 x 720,
15 Hz). It keeps the first N = min(video frames, robot states) frames and every third of them (5 Hz). The frames are
scaled to [-1, 1] and resized to 192 x 320, bilinear without antialiasing, in float32. The SVD VAE then encodes them
in bfloat16, in batches of 64. Each latent is a draw from the VAE posterior (`latent_dist.sample()`, seeded per
episode and camera) times the scaling factor 0.18215. The three views are truncated to a common length. Episodes with
fewer than 6 usable frames are skipped. Latents are stored as bfloat16, which is lossless because the encoder ran in
bfloat16.

**Instructions.** An episode's instructions are `language_instruction1..3` from `aggregated-annotations-030724.json`.
Without an annotation, the episode's `current_task` is used, and failing that "". Training conditions on the first
instruction.

**Robot states and actions.** The record keeps the 15 Hz `observation/robot_state/cartesian_position` (position in
metres and xyz Euler angles in radians, in the robot base frame), `gripper_position` and their count `n_joint`. A
window's action for a frame is that frame's state, taken at 15 Hz index 3f. It is scaled to [-1, 1] by the 1st and
99th percentiles in `stat.json`.

**Windows and statistics (`make_meta.py`).** `{split}_sample.json` lists one entry per possible current frame f of an
episode with F latent frames, for 0 <= f < max(1, F - 4), sorted by (episode id, f). `stat.json` holds the 1st and
99th percentiles (numpy, linear interpolation) of the 7-d state at the training windows' current frames. The script
prints order-independent SHA-256 checksums of the window sets and of `stat.json`.

## Relation to the data the paper used

The paper's data was built by the same procedure. Two things differ: the paper's episode set also required a stereo
depth recording of every camera, made outside the public release, and its frame counts took that recording's
length into account. So the public pipeline reproduces the paper's split and window rules, but not every episode,
id and frame. We compared the two directly:

| | paper | public pipeline |
|---|---|---|
| episodes (train / val) | 72,302 / 769 | 72,622 / 771: all of the paper's, plus 322 more (319 / 3) |
| split of the paper's episodes | | the same for all but 5 |
| instructions of the paper's episodes | | the same for all but 94 |
| episode ids | uuid rank among the episodes with stereo depth | uuid rank among all complete episodes (differ) |
| 5 Hz frames per episode | min(video, stereo depth, states) / 3 | min(video, states) / 3: the same for about 80 % of episodes, one frame longer for the rest |
| windows (train / val) | 7,141,098 / 80,730 | same rule, per episode |

The 5 split and 94 instruction differences come from the directories with several metadata files. The paper took the
one its file system listed first, which is not portable, so the public pipeline takes the first in sorted order.

The window generator itself is exact. Run on the paper's own packed latents, `make_meta.py` reproduces the paper's
training and validation window sets exactly. It reproduces `stat.json` to within 7e-9, the same with numpy 1.26 and
2.5, for an untraced reason.

The encoder reproduces the paper's preprocessing up to bfloat16 rounding. For two re-encoded validation episodes,
the robot states, instructions and the actions of all their windows are identical. Their latents differ from the
paper's by a mean absolute difference of 0.0016 to 0.0018, against a latent standard deviation of about 0.85. About
62 % of elements are bit-identical and 90 % lie within two bfloat16 ulps, with both current libraries and the library
versions the paper's data was encoded with. The rest of the difference was not traced. The VAE's posterior noise is
far below one ulp, so it is not the cause. No model has been trained on re-encoded data.
