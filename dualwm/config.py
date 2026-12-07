"""Settings of DualWM: model, data and training. Paths come from the command line or the environment:

  DUALWM_SVD_PATH    stabilityai/stable-video-diffusion-img2vid (a local snapshot directory)
  DUALWM_CLIP_PATH   openai/clip-vit-base-patch32 (a local snapshot directory)

Defaults are the values used for the paper's models.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields


@dataclass
class DualWMConfig:
    # pretrained components
    svd_path: str = os.environ.get("DUALWM_SVD_PATH", "stabilityai/stable-video-diffusion-img2vid")
    clip_path: str = os.environ.get("DUALWM_CLIP_PATH", "openai/clip-vit-base-patch32")

    # window layout: 6 history frames, the current frame and 4 new frames at 5 Hz; views of 192 x 320 pixels
    num_history: int = 6
    num_frames: int = 5
    height: int = 192                     # one view; the views are stacked along the height in the latent
    width: int = 320
    action_dim: int = 7                   # end-effector position, Euler angles (xyz), gripper; scaled to [-1, 1]
    text_cond: bool = True
    fps: int = 7                          # SVD micro-conditioning, as in Ctrl-World
    motion_bucket_id: int = 127
    gradient_checkpointing: bool = True

    # DINO head and training (supplement, "Implementation details")
    dino_head: bool = True                # False: the video-only base model (no DINO channels or head)
    gate_views: tuple | None = (0, 1)     # copy gate on the two exterior cameras; None = no gate
    df_weight: float = 0.05               # weight of the DINO loss against the EDM loss
    df_conf_alpha: float = 1.0
    df_true_prob: float = 0.05            # pass 2 takes the real DINO features
    df_drop_prob: float = 0.1             # pass 2 takes zeros
    df_hist_drop_prob: float = 0.15       # DINO history dropped
    pix_drop_prob: float = 0.15           # pixel-context dropout
    diff_weight: float = 1.0              # 0: the predictor-only control (no generative loss)

    # data
    packed_root: str = ""                 # root of the packed latents (scripts/data/pack_latents.py)
    meta_dir: str = ""                    # train_sample.json, val_sample.json, stat.json
    down_sample: int = 3                  # the latents are at 5 Hz, the robot states at 15 Hz
    view_select: str | None = None        # None: all three views; "ext_random": one exterior camera per sample

    # optimization
    seed: int = 2234
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    df_head_lr_mult: float = 10.0         # the head: 10x the learning rate, no weight decay
    max_grad_norm: float = 1.0
    train_batch_size: int = 4             # per GPU (global batch 32 on 8 GPUs)
    gradient_accumulation_steps: int = 1
    mixed_precision: str = "bf16"
    ema_decay: float = 0.9995
    max_train_steps: int = 118_000
    checkpointing_steps: int = 2000
    num_workers: int = 8
    prefetch_factor: int = 4
    log_every: int = 100
    output_dir: str = "runs/dualwm"
    init_ckpt: str = ""                   # warm start (the base Ctrl-World model's EMA weights)
    init_step: int = 0                    # global step of the warm start (80,000 for the paper's models)
    wandb_project: str = ""               # empty: no wandb

    # sampling
    num_inference_steps: int = 50
    min_guidance_scale: float = 1.0
    max_guidance_scale: float = 2.0
    feedback: str = "damped"
    band: tuple | None = (1.0, 20.0)

    extra: dict = field(default_factory=dict)

    @classmethod
    def field_names(cls):
        return [f.name for f in fields(cls)]


def add_config_args(parser):
    """Add every field of DualWMConfig as --<name> (bools as --<name> / --no_<name>; tuples comma-separated)."""
    d = DualWMConfig()
    for f in fields(DualWMConfig):
        if f.name == "extra":
            continue
        v = getattr(d, f.name)
        if isinstance(v, bool):
            parser.add_argument(f"--{f.name}", dest=f.name, action="store_true", default=None)
            parser.add_argument(f"--no_{f.name}", dest=f.name, action="store_false")
        elif isinstance(v, tuple) or f.name in ("gate_views", "band"):
            parser.add_argument(f"--{f.name}", type=str, default=None,
                                help="comma-separated, or 'none'")
        elif f.name == "view_select":
            parser.add_argument(f"--{f.name}", type=str, default=None, choices=["ext_random", "ext1", "ext2", "wrist"])
        else:
            parser.add_argument(f"--{f.name}", type=type(v), default=None)
    return parser


def config_from_args(a) -> DualWMConfig:
    """DualWMConfig with the parsed command-line values that were given."""
    cfg = DualWMConfig()
    for name in DualWMConfig.field_names():
        v = getattr(a, name, None)
        if v is None:
            continue
        if name == "gate_views":
            v = None if str(v).lower() == "none" else tuple(int(x) for x in str(v).split(",") if x.strip())
        elif name == "band":
            v = None if str(v).lower() == "none" else tuple(float(x) for x in str(v).split(","))
        setattr(cfg, name, v)
    return cfg
