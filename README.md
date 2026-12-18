# DualWM: Feature-Space Planning and Video Generation from a Single Diffusion Network

**Jai Bardhan, Elizaveta Isianova, Josef Sivic, Vladimir Petrik**

Czech Institute of Informatics, Robotics and Cybernetics (CIIRC), Czech Technical University in Prague

[![arXiv](https://img.shields.io/badge/arXiv-2612.29191-b31b1b)](https://arxiv.org/abs/2612.29191)
[![Project page](https://img.shields.io/badge/Project-Page-1f72b8)](https://jaibardhan.com/dualwm/)
[![Hugging Face model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffc107)](https://huggingface.co/jaibrdhn/DualWM)

DualWM is an action-conditioned video world model for robot manipulation whose diffusion network also predicts the
DINOv2 features of the future. The same weights are used in two ways:

- **Planning.** In its first denoising call the network's DINO head outputs a forecast of the future in DINOv2 feature
  space (the *DINO forecast*), at the cost of one network call. The planner compares the forecast with the DINO
  features of a goal image and optimizes the actions with the cross-entropy method. Over several chunks it rolls the
  forecast forward in DINO space without generating pixels.
- **Video generation.** During sampling, the head's estimate is fed back to the network as extra input channels
  (*damped band feedback*), which keeps the generated video consistent with the semantic prediction.

The backbone is [Ctrl-World](https://github.com/Robert-gyj/Ctrl-World) (an action-conditioned Stable Video Diffusion
UNet) trained on [DROID](https://droid-dataset.github.io/) with two exterior cameras and a wrist camera.

## Repository layout

```
dualwm/
  config.py                      all settings (model, data, training, sampling); defaults = the paper's values
  models/
    world_model.py               DualWM: UNet + action encoder + DINO head, the training objective (two passes)
    dino_head.py                 pyramid DINO head with confidence and copy gate, DINOv2 teacher, DINO loss
    sampler.py                   Euler sampler with guidance and DINO feedback schedules (damped band, chain, ...)
    unet_spatio_temporal_condition.py, pipeline_stable_video_diffusion.py   SVD components (from Ctrl-World / diffusers)
    load.py, ema.py
  data/
    droid.py                     DROID windows from packed SVD latents
    packed_reader.py             reader of the packed latent format
  eval/, planning/               generation metrics, forecast evaluation, CEM planner
scripts/
  train.py, merge_ema.py         training (Accelerate + FSDP) and EMA export
  generate.py                    one-window demo
  data/, eval/, plan/            data preparation, evaluation and planning entry points
configs/accelerate_fsdp.yaml
docs/                            DATA.md, EVAL_GENERATION.md, PLANNING.md
```

## Installation

The environment is pinned in `uv.lock` (Python 3.12, PyTorch 2.10 with CUDA 12.8, and the exact library versions the
paper's models were trained and evaluated with). With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra all          # creates .venv with everything; --extra eval or --extra data for a part
source .venv/bin/activate
```

The extras: `eval` (LPIPS, DISTS, SSIM, FID/FVD for `scripts/eval`), `data` (`scripts/data` and `scripts/plan`, which
also need an `ffmpeg` binary on the PATH, e.g. from your system's package manager) and `wandb` (training logs).

With conda instead (this also installs ffmpeg):

```bash
conda env create -f environment.yml && conda activate dualwm
```

Or with pip only: `pip install -r requirements.txt && pip install -e . --no-deps`.

Pretrained components (downloaded from the Hugging Face Hub, or pointed to local snapshots):

```bash
export DUALWM_SVD_PATH=stabilityai/stable-video-diffusion-img2vid    # or a local snapshot directory
export DUALWM_CLIP_PATH=openai/clip-vit-base-patch32
```

DINOv2-B/14 is loaded through `timm` (`vit_base_patch14_dinov2.lvd142m`).

## Checkpoints

The weights of DualWM (three views) and DualWM (exterior only) are on the Hugging Face Hub
([jaibrdhn/DualWM](https://huggingface.co/jaibrdhn/DualWM)):

```python
from dualwm.models.load import build_model
model = build_model("3view")        # or "exterior"; downloaded on first use, then loaded from the Hugging Face cache
```

Every script's `--ckpt` / `--ckpt_path` takes these names too (`--ckpt 3view`), or a local file. To download the files
yourself:

```bash
huggingface-cli download jaibrdhn/DualWM config.json dualwm_3view_118k.safetensors --local-dir checkpoints
huggingface-cli download jaibrdhn/DualWM config.json dualwm_exterior_118k.safetensors --local-dir checkpoints
```

The exterior-only model takes one exterior camera: `DroidWindows(...).window(episode_id, frame, view="ext1")` (or
`"ext2"`), and `scripts/generate.py --ckpt exterior --view ext1`.
The checkpoints are fine-tuned from Stable Video Diffusion and are distributed under the Stability AI Community License
(see the model repository). Powered by Stability AI.

## Model

Each camera view (192 x 320 pixels) is encoded by the SVD autoencoder into a 4 x 24 x 40 latent, and the three views
are stacked along the height. A window holds six history frames (0.8 to 4.8 s back), the current frame and the next
four frames at 5 Hz (one 0.8 s chunk). Every frame enters the UNet as

```
[noisy latent 4 | current-frame latent 4 | DINO features 768 | confidence 1]  = 777 channels
```

The DINO head reads the four decoder blocks of the UNet (a feature pyramid), predicts the 768-d DINOv2 features of
every latent cell and a confidence, and, through a copy gate on the exterior cameras, can copy the newest history
frame's features where the scene is static. Training runs two passes per step: the first (no gradient, zero fed-back
input) gives the head's estimate, which the second pass takes as input; the loss is the EDM loss plus 0.05 x the
confidence-weighted cosine loss to the DINOv2 features of the decoded real frames. History frames carry their real
DINO features (the *DINO history*); for 15 % of the samples the pixel context is dropped, so the network learns to
forecast from DINO features alone.

## Training

The paper's models start from the EMA weights of a Ctrl-World model trained on DROID for 80k steps and train for 38k
further steps on one node with 8 GPUs (global batch 32, about 28 h on H200):

```bash
accelerate launch --config_file configs/accelerate_fsdp.yaml scripts/train.py \
    --packed_root $DATA/droid_packed --meta_dir $DATA/meta \
    --init_ckpt $CKPT/base_80k_ema.pt --init_step 80000 --max_train_steps 118000 \
    --output_dir runs/dualwm
python scripts/merge_ema.py --checkpoint_dir runs/dualwm/checkpoint-118000 --output runs/dualwm/dualwm_118k_ema.pt
```

Variants from the paper: `--view_select ext_random` (exterior-only model: one exterior camera per sample),
`--gate_views none` (no copy gate), `--diff_weight 0` (predictor-only control) and `--no_dino_head` (Base: the same
video model without the DINO head, trained with the EDM loss alone; with no `--init_ckpt` training starts from SVD).
A base checkpoint warm-starts DualWM exactly: its input convolution is zero-padded with the DINO channels. Settings and
defaults are in `dualwm/config.py`.

No data ships with this repository. [docs/DATA.md](docs/DATA.md) describes how to build `$DATA` (packed latents,
window lists and action statistics) from the public DROID release.

## Sampling

```python
import torch
from dualwm.config import DualWMConfig
from dualwm.data.droid import DroidWindows
from dualwm.models.load import build_model
from dualwm.models.sampler import encode_actions, sample_window

cfg = DualWMConfig(packed_root=DATA + "/droid_packed", meta_dir=DATA + "/meta")
model = build_model("3view", cfg)               # bf16 on CUDA, eval mode
w = DroidWindows(cfg, "val", his_dropout=False).window(episode_id, frame_now)
lat = w["latent"][None].cuda().bfloat16(); act = w["action"][None].cuda().bfloat16()
his, cur = lat[:, :6], lat[:, 6]
out = sample_window(model, cur, his, encode_actions(model, act, [w["text"]]),
                    feedback="damped", band=(1.0, 20.0), dino_history=model.dino_history(his))
frames = model.decode_views(out.latents)       # (B, views, 5, 3, 192, 320) in [0, 1]
forecast = out.forecast                        # DINO forecast of the window, (B, 5, 768, 72, 40)
```

`feedback` is one of `damped` (default), `chain`, `forecast`, `none` and `oracle` (with `oracle_features`, a
diagnostic); `band=None` feeds at every step. A checkpoint without the DINO head (Base) is sampled by the same
function. `scripts/generate.py` runs this for one window and saves the frames. Video generation uses 50 Euler steps from
sigma = 700 with classifier-free guidance on the actions and text (scale ramped from 1 to 2 over the frames);
damped band feedback feeds the head's running estimate for sigma in [1, 20].

## Evaluation and planning

- [docs/EVAL_GENERATION.md](docs/EVAL_GENERATION.md): one-chunk sample sets and ten-chunk rollouts.
- [docs/PLANNING.md](docs/PLANNING.md): the DINO forecast evaluation and offline goal-image planning on DROID.

## Citation

```bibtex
@misc{bardhan2026dualwm,
  title         = {{DualWM}: Feature-Space Planning and Video Generation from a Single Diffusion Network},
  author        = {Bardhan, Jai and Isianova, Elizaveta and Sivic, Josef and Petrik, Vladimir},
  year          = {2026},
  eprint        = {2612.29191},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.29191}
}
```

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). It builds on Ctrl-World (MIT) and diffusers
(Apache 2.0); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for these and for the licenses of the pretrained
models and the dataset.
