# Generation evaluation

This is how the video results of the paper are computed: one-chunk sample sets and ten-chunk rollouts on held-out DROID
windows, scored against the autoencoded real frames. The code is in `dualwm/eval/` (library) and `scripts/eval/`
(entry points).

## Protocol

**Windows.** The evaluation windows are a seeded draw over the val split's window list (`meta/val_sample.json`):
`torch.randperm(n, generator=seed 42)[:256]`. A window is the six history frames (0.8 to 4.8 s back), the current frame
and the frames after it, at 5 Hz, with the recorded actions and the episode's instruction. The held-out draw of the
supplement uses `--eval_seed 43`. The 256 windows of seed 42 come from 196 episodes. No window list ships with the code:
the scripts draw it from the val list built by `scripts/data`. The draw depends on that list's order. With the paper's
val list (80,730 windows), this check gives the checksums below:

```python
import hashlib, json, torch
s = json.load(open("meta/val_sample.json"))
for seed in (42, 43):
    idx = torch.randperm(len(s), generator=torch.Generator().manual_seed(seed))[:256].tolist()
    txt = "\n".join(f"{s[i]['episode_id']} {s[i]['frame_ids'][0]}" for i in idx)
    print(seed, hashlib.sha256(txt.encode()).hexdigest())
# 42 0682030d61f1f70daeab63db752593610bc0475b36b879b91cbdf4980eff60dd  (196 episodes)
# 43 290a22f8171561b3a96979e4e0816bb8c03439fbcf327a7fea3a871a7424b445  (182 episodes)
```

**Reference frames.** Generated frames are compared with the real latents decoded by the same VAE, so no model is
charged for the autoencoder. Every view is decoded as its own clip.

**One-chunk sample sets** (`scripts/eval/sample_sets.py`). For each window the model generates the chunk (frames 1-4
after the current frame) 8 times from the real context. Each sample has its own seed, keyed to the window and the sample
index, so the sampler noise is paired across models. The DINO history holds the history frames' DINO features. Per view,
averaged over the samples:

| column | definition |
|---|---|
| `psnr` | 10 log10(1 / MSE), with the MSE over the chunk's four frames (pixels in [0, 1]) |
| `ssim` | SSIM per frame (scikit-image, uint8), averaged |
| `lpips` | AlexNet LPIPS; its spatial map averaged over the chunk |
| `dists` | DISTS per frame (torchmetrics), averaged |
| `sharp` | \|log\| of the ratio of the frame's Laplacian variance to the real frame's (0 = as sharp as the real frame) |

**Rollouts** (`scripts/eval/rollouts.py`, `scripts/eval/score_rollouts.py`). The model generates 10 chunks (8 s, 41
frames) per window, one rollout each. The context of each chunk is the six entries before the current frame in a buffer.
The buffer starts with the real history and current frame and receives the last generated frame of every chunk. The DINO
history is the DINO features of each buffer frame decoded alone, generated frames included. The actions are the recorded
ones. Sampler noise comes from the global random stream: it is seeded once with `--eval_seed` and consumed window after
window in shard order. Two models are therefore noise-paired when they run the same windows with the same shard layout
(8 shards in the provided launcher).

Each generated frame (frame 0, the given real frame, is excluded) gets PSNR, SSIM, LPIPS and DISTS against the real
frame. Horizons are chunk 0 (frames 1-4), chunks 1-4, chunks 5-9 and all chunks.
- **FID:** the Fréchet distance of Inception-v3 pool features (torch-fidelity's TF-compatible network) over the frames of a
  view and horizon, pooled over windows.
- **FVD:** the Fréchet distance of I3D features of the 16-frame clips of frames 1-16 and 25-40.

**View groups.** `ext` is the two exterior cameras: per-frame metrics are averaged per window, and FID / FVD pool the
frames of both cameras. `wrist` is the wrist camera, and `all` averages the three views.

**Intervals.**
- Means carry a 95 % window-bootstrap interval.
- Paired differences (run - reference, on the common windows) carry 95 % bootstrap intervals over windows and over
  episodes (2,000 resamples; whole episodes resampled).
- FID and FVD differences are computed on the same resampled windows in both runs (100 resamples).

## Feedback schedules

The sampler's DINO feedback is chosen with `--feedback` and `--band` (defaults: damped band feedback, band [1, 20]):

| row of the paper | arguments |
|---|---|
| damped band | `--feedback damped --band 1,20` (default) |
| at every step | `--feedback chain --band none` |
| no feedback | `--feedback none` |
| band feedback (previous step's estimate in the band) | `--feedback chain --band 1,20` |
| oracle features (an upper bound, needs the real future) | `--feedback oracle --band 1,20` |

All schedules use 50 Euler steps from sigma 700, with classifier-free guidance on the actions and text ramped from 1 to 2
over the window's frames.

## Running it

Weights needed besides the checkpoint: SVD and CLIP (`--svd_path`, `--clip_path` or `DUALWM_SVD_PATH` /
`DUALWM_CLIP_PATH`), DINOv2-B/14 (timm downloads it), and for FVD the I3D TorchScript used by StyleGAN-V's FVD
implementation (`--i3d_weights`). torch-fidelity downloads the Inception weights unless `--inception_weights` is given.

All stages on one machine, the 8 shards spread over its GPUs:

```bash
CKPT=ckpts/dualwm_118k.pt OUT=eval/dualwm DATA=/data/droid I3D=weights/i3d_torchscript.pt \
    bash scripts/eval/run_generation_eval.sh
# a second run, paired against the first:
CKPT=ckpts/dualwm_118k.pt OUT=eval/dualwm_none FEEDBACK=none REF=eval/dualwm DATA=/data/droid \
    I3D=weights/i3d_torchscript.pt bash scripts/eval/run_generation_eval.sh
```

Or stage by stage (each script takes `--shard_idx i --num_shards n`):

```bash
python scripts/eval/sample_sets.py  --ckpt_path $CKPT --packed_root $DATA/droid_packed --meta_dir $DATA/meta \
    --output_dir $OUT/sets --num_shards 8 --shard_idx 0
python scripts/eval/rollouts.py     --ckpt_path $CKPT --packed_root $DATA/droid_packed --meta_dir $DATA/meta \
    --output_dir $OUT/rollouts --num_shards 8 --shard_idx 0
python scripts/eval/score_rollouts.py --dumps $OUT/rollouts --out $OUT/rollout_scores --i3d_weights $I3D \
    --num_shards 8 --shard_idx 0
python scripts/eval/report.py sets $OUT/sets [--ref $REF/sets]
python scripts/eval/report.py rollouts $OUT/rollout_scores [--ref $REF/rollout_scores]
```

## Outputs

| file | content |
|---|---|
| `sets/rows_shard<i>of<n>.jsonl` | one row per window: `psnr_<view>`, `ssim_<view>`, `lpips_<view>`, `dists_<view>`, `sharp_<view>`, `episode_id` |
| `sets/frames_w<window>.npz` | with `--save_frames`: the samples, real frames and current frame (uint8) |
| `rollouts/dumps/sample_<window>.npz` | `pred_rgb`, `gt_rgb` (views, 41 frames, 192, 320, 3) uint8; `episode_id`, `frame_ids`, `text` |
| `rollout_scores/shards/rows_<i>.csv` | per window, view and frame: `psnr`, `ssim`, `lpips`, `dists`, `chunk` |
| `rollout_scores/shards/feats_<i>.npz` | Inception features (`inc_g`, `inc_r`), I3D clip features (`i3d_g`, `i3d_r`), window and episode ids |
| `*/report[_vs_<ref>].{json,md}` | means, FID / FVD and paired differences |

In the rollout report JSON:
- `means[metric][view group][horizon]` is (mean, low, high, n).
- `fid[view group][horizon]` and `fvd[view group]` hold the distances.
- `paired[...]` holds the differences with `ci_window` and `ci_episode`.

The main video table of the paper reads the `ext` and `wrist` groups at horizon `all`. The supplement's per-view tables
read `ext1`, `ext2` and `wrist`: one chunk from the sets report, and the rollouts by horizon.
