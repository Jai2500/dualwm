# Goal-image planning with the DINO forecast

DualWM plans toward a goal image with the DINO forecast. The forecast is the DINO head's estimate in the first network
call of a chunk, made with zero fed-back input, so it costs one call per 0.8 s chunk and needs neither the decoder nor
the target encoder.

## Method (`dualwm/planning/`)

- **DINO-space rollout** (`rollout.py`).
  - Chunk 0 sees the real context: the current frame and six history frames 0.8 s apart, with their latents. The DINO
    history holds each history frame's DINOv2 features, the frame decoded alone.
  - Later chunks run without pixels:
    - the history latents and the current frame's latent are zero, as under pixel-context dropout in training;
    - the DINO history holds the real frames still in the window and the model's own forecasts, each with its
      confidence;
    - the current frame enters with neither pixels nor DINO features.
  - Each chunk is one network call: no guidance, the noise drawn per chunk and shared by all candidates.
- **Cost** (`planner.py`): J = 1 − cos(ẑ, z_g), averaged over the latent cells.
  - ẑ is the forecast of the last frame of the last chunk.
  - z_g = DINO(Dec(Enc(goal))): the goal frame passes through the autoencoder round trip, like the training target.
  - The three-view model stacks ext1, ext2 and the wrist camera into one input. The exterior-only model is rolled out
    once per requested camera, and the costs are averaged.
- **Actions** (`actions.py`).
  - An action step is [dx, dy, dz, rotation (Euler xyz of R_{t+1} R_tᵀ), d gripper] in the robot base frame.
  - Steps are integrated from the current flange pose and interpolated to the model's 5 Hz frames. Positions and the
    gripper are interpolated linearly, rotations along the step's rotation vector.
  - Before they enter the model, poses are scaled to [−1, 1] with the data pipeline's `stat.json` (`--meta_dir`).
- **Search** (`cem.py`): the cross-entropy method.
  - 300 samples, 15 iterations, 10 elites.
  - Initial standard deviation 0.1, with the current mean kept as sample 0.
  - Positions and rotations are clipped to ±0.1 and the gripper to ±0.75.
  - The plan is the final mean.

## Offline protocol (`scripts/plan/`)

The protocol is the DROID protocol of JEPA-WMs (Terver et al., 2025), run on our own windows. Given the current frames
and a goal frame, the planner optimizes the action steps, and the plan is executed open loop. The action error is

E = Σ over x, y, z of |Σ_t planned_t − Σ_t recorded_t|  (reported in cm, ± standard error over episodes)

### Window lists

`scripts/plan/make_lists.py` builds the four lists the paper used. It is deterministic: given the same inputs it writes
the same files.

| list | windows | episodes | horizon | paper |
|---|---|---|---|---|
| `droid_cloth.jsonl` | 110 | 55 | 3 steps of 0.27 s (1 chunk) | "cloth" |
| `droid_other.jsonl` | 110 | 55 | 3 steps of 0.27 s (1 chunk) | "other tasks" |
| `droid_subtasks.jsonl` | 27 | 26 | 6 to 18 steps (2 to 6 chunks) | "subtasks" (multi-chunk) |
| `lab.jsonl` | 64 | 14 | 3 steps of 0.53 s | "lab" (JEPA-WMs' lab set) |

- **How each set is chosen.**
  - `droid_cloth`: 55 held-out DROID episodes picked by hand: wiping, folding, and cloth moved as an object. They are
    listed in the script with the RoboInter span of the cloth part. Two windows are drawn per episode with seed 0.
  - `droid_subtasks`: RoboInter subtasks of held-out episodes, 8 per skill (pick, place, transfer) and 3 push, drawn
    with seed 42. A subtask is eligible if:
    - its quality ratings are primary;
    - it lasts 2 to 6 chunks;
    - its start begins a held-out window;
    - its goal lies within the episode's windows.
  - `droid_other`: 55 successful held-out episodes drawn uniformly with seed 2027. Eligible episodes:
    - are in neither set above;
    - match none of the cloth keywords, in their instructions or their RoboInter subtask texts;
    - have all three cameras and at least 33 frames.
    Two windows are drawn per episode.
  - `lab`: drawn as the JEPA-WMs sampler draws: a file uniformly, then a start frame uniformly, with seed 0.
- **Fields of a window.**
  - `start` and `frames`: the 15 Hz frames of the start and of the end of every action step.
  - `gt_actions`: the recorded per-step deltas.
  - `instruction`: the instruction the planner gets.
  - `droid_dir` and `droid_uuid`: the DROID episode.
  - `left_cam`: the exterior camera that DROID's metadata names `left_mp4_path`; the baselines see this camera.
  - `traj_id`: the episode id of the data pipeline's index.
  - `path`: the episode file to build or read.

```bash
python scripts/plan/make_lists.py --droid_raw /data/droid_raw/1.0.1 --index $DATA/droid_index.jsonl \
    --val_sample $DATA/droid_meta/val_sample.json --robointer /data/RoboInter-Data --jepa_wms_data $JEPA_WMS_DATA \
    --out $LISTS
```

| input | from |
|---|---|
| `--droid_raw` | the raw DROID 1.0.1 release, with `aggregated-annotations-030724.json` at its root |
| `--index`, `--val_sample` | the data pipeline (`scripts/data/`) |
| `--robointer` | the RoboInter release: `Annotation_raw/droid_annotation.pkl`, `RoboInter_Data_Qsheet.json` and `RoboInter_Data_RawPath_Qmapping.json`. The pickle is about 21 GB; the script peaks at about 120 GB of RAM. |
| `--jepa_wms_data` | the lab set released with JEPA-WMs |

The episode ids name the files and order the draws, so the lists match the paper's only with the paper's episode index.
The script prints each file's SHA-256; the paper's lists are:

| file | SHA-256 |
|---|---|
| `droid_cloth.jsonl` | `cd008d18696222010334bf07c8b162daf575a36f9aef71319fe23a30fd7f57c2` |
| `droid_subtasks.jsonl` | `c2b735efb29bb2a93335c2371c322d3ac3310f5015726f00c9321d3c69c81c7a` |
| `droid_other.jsonl` | `76435e4d06bc004f0def413cc6f6871c97b8c939d7047adfbb274f517a1ab51d` |
| `lab.jsonl` | `031e2d6344803e9d38652608d2a80b200f38cf086f0535d02fdac82d5e432872` |

### Building the episode files

The planner reads native 1280 × 720 frames and encodes them itself. Its context frames lie up to 4.8 s before the start,
so it needs the raw videos rather than the training latents. The builder extracts only the frames a planner reads:

```bash
python scripts/plan/build_planning_set.py --droid_raw /data/droid_raw/1.0.1 --out $PLAN_DATA \
    --episodes $LISTS/droid_cloth.jsonl $LISTS/droid_other.jsonl $LISTS/droid_subtasks.jsonl
```

- Decoding uses ffmpeg through mediapy; pass `--ffmpeg` if ffmpeg is not on PATH.
- The files use the layout of the lab set released with JEPA-WMs: `episode_data/observation/{cartesian_position,
  gripper_position, joint_position, exterior_image_1_left, exterior_image_2_left, wrist_image_left}`.

### Running and summarizing

```bash
# three views
python scripts/plan/run_offline.py --ckpt dualwm_3v.pt --episodes $LISTS/droid_cloth.jsonl --data_root $PLAN_DATA \
    --meta_dir $DATA/droid_meta --views ext1,ext2,wrist --crop native --step_raw 4 --out runs/plan/cloth_3v
# exterior only (DROID's ext2 camera)
python scripts/plan/run_offline.py --ckpt dualwm_ext.pt --episodes $LISTS/droid_cloth.jsonl --data_root $PLAN_DATA \
    --meta_dir $DATA/droid_meta --views ext2 --crop native --step_raw 4 --out runs/plan/cloth_ext
# lab set (exterior only; 640 x 480 frames at 30 Hz)
python scripts/plan/run_offline.py --ckpt dualwm_ext.pt --episodes $LISTS/lab.jsonl --data_root $JEPA_WMS_DATA \
    --meta_dir $DATA/droid_meta --views ext2 --crop centre169 --hz_raw 30 --step_raw 8 --out runs/plan/lab_ext
python scripts/plan/summarize.py runs/plan/cloth_3v runs/plan/cloth_ext --ref runs/plan/cloth_3v
```

- **Context.** The current frame and six frames 0.8 s before it; frame 0 is repeated before the recording starts.
  `--history fresh` uses the current frame and pose seven times instead.
- **Seeds.** Window i uses seed 1000 + i for the autoencoder samples and the rollout noise, and 7919 + i for CEM.
- **Sharding.** `--shard i/n` runs windows i, i + n, and so on. The planner resumes from `<out>/episodes.json`.
- **Cost.** A plan with the full budget takes about 3.5 min with three views on one GPU (batch 16), and about 1 min
  with one view.
- **Reproducibility.** CEM amplifies small numerical differences. The same GPU type reproduces a plan exactly, but
  another GPU type can reach a different plan for the same window. The set's mean E is the quantity to compare.

### Baselines

DINO-WM, JEPA-WM and V-JEPA 2-AC are not part of this repository. To compare with them:

1. Run their DROID checkpoints with the authors' code (github.com/facebookresearch/jepa-wms) on the same episode files.
   Its `franka_custom` loader reads the files built above.
2. Use the same windows and CEM settings, with the planner's action step set to 4 frames of 15 Hz video. This is their
   DROID training cadence; on these files use `fps: 8` in their config.
3. Give each baseline one frame of its own training camera, DROID's `left_mp4_path`: the window's `left_cam`.
4. Score their plans with the same E, using `gt_actions`.

## The forecast in rollouts (`scripts/eval/forecast_probe.py`)

This script reproduces the supplement's forecast table and its paired intervals.

- **Rollouts.** It runs ten-chunk video rollouts (50 Euler steps, guidance 1 → 2, damped band feedback) on 256
  held-out windows, drawn with seed 42.
- **Scoring.** At each chunk it scores five predictions by their cosine to the real future's DINOv2 features. The
  scores are taken per camera view, over window frames 1 to 4:
  - the copy baseline;
  - DINO of the one-step latents;
  - the DINO forecast;
  - the head's estimate at the last step;
  - DINO of the generated frames.

```bash
for s in 0 1 2 3 4 5 6 7; do
  python scripts/eval/forecast_probe.py --ckpt dualwm_3v.pt --packed_root $DATA/droid_packed --meta_dir $DATA/meta \
      --num_windows 256 --chunks 6 --shard $s/8 --out runs/forecast/dualwm
done
python scripts/eval/forecast_probe.py --summarize runs/forecast/dualwm
```

The sampler noise comes from the global random generator, seeded once per shard. Two runs are therefore noise-paired
only when they use the same windows and shard layout.
