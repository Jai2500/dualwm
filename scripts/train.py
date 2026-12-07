"""Train DualWM (Accelerate + FSDP).

The paper's models start from the EMA weights of a Ctrl-World model trained on DROID for 80k steps and train 38k
further steps on one node of 8 GPUs (batch 4 per GPU, global batch 32, bf16, EMA 0.9995):

  accelerate launch --config_file configs/accelerate_fsdp.yaml scripts/train.py \
      --packed_root $DATA/droid_packed --meta_dir $DATA/meta \
      --init_ckpt $CKPT/base_80k_ema.pt --init_step 80000 --max_train_steps 118000 \
      --output_dir runs/dualwm

With --no_dino_head the same script trains the video-only base model (the EDM loss alone).

Checkpoints (checkpoint-<step>/) hold the FSDP state (Accelerate's save_state), one EMA shard per rank
(ema_rank<r>.pt) and ema_keys.json; scripts/merge_ema.py turns the EMA shards into one .pt for evaluation. A run
resumes from its newest complete checkpoint.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import math
import os
import random
import sys

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, set_seed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dualwm.config import add_config_args, config_from_args          # noqa: E402
from dualwm.data.droid import DroidWindows                            # noqa: E402
from dualwm.models.ema import EMAModuleWrapper                        # noqa: E402
from dualwm.models.load import load_state_dict, pad_conv_in           # noqa: E402
from dualwm.models.world_model import DualWM                          # noqa: E402


def _step_of(path):
    try:
        return int(os.path.basename(path).replace("checkpoint-", "").split("-")[0])
    except ValueError:
        return -1


def latest_checkpoint(output_dir):
    dirs = [d for d in glob.glob(os.path.join(output_dir, "checkpoint-*"))
            if os.path.isdir(d) and os.path.isfile(os.path.join(d, "_COMPLETE"))]
    dirs = sorted(dirs, key=_step_of)
    return dirs[-1] if dirs and _step_of(dirs[-1]) > 0 else None


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    cfg = config_from_args(p.parse_args())
    if not cfg.packed_root or not cfg.meta_dir:
        p.error("--packed_root and --meta_dir are required")

    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps, mixed_precision=cfg.mixed_precision,
        log_with="wandb" if cfg.wandb_project else None, project_dir=cfg.output_dir,
        kwargs_handlers=[InitProcessGroupKwargs(timeout=datetime.timedelta(minutes=30))])
    set_seed(int(cfg.seed), device_specific=True)

    # build the model one local rank at a time (host memory)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    per_node = min(torch.cuda.device_count() or 1, accelerator.num_processes)
    for i in range(per_node):
        if local_rank == i:
            model = DualWM(cfg)
        accelerator.wait_for_everyone()
    if cfg.init_ckpt and accelerator.is_main_process:
        sd = load_state_dict(cfg.init_ckpt)
        narrow = sd.get("unet.conv_in.weight") is not None and \
            sd["unet.conv_in.weight"].shape[1] < model.unet.conv_in.weight.shape[1]
        sd = pad_conv_in(model, sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad = [k for k in missing if k.startswith(("unet.", "action_encoder."))]
        if bad:
            raise RuntimeError(f"warm start {cfg.init_ckpt}: {len(bad)} UNet / action-encoder keys missing ({bad[:3]})")
        new_head = any(k.startswith("df_head.") for k in missing)
        print(f"[init] {cfg.init_ckpt}: {len(sd) - len(unexpected)} tensors loaded"
              f"{'; conv_in zero-padded to the DINO block' if narrow else ''}"
              f"{'; DINO head newly initialized' if new_head and model.df_head is not None else ''}", flush=True)
        del sd
    accelerator.wait_for_everyone()
    if accelerator.distributed_type.value != "FSDP":
        model.to(accelerator.device)
    model.train()

    # AdamW: the DINO head at df_head_lr_mult x the learning rate and no weight decay
    head = [p_ for n, p_ in model.named_parameters() if p_.requires_grad and n.startswith("df_head.")]
    base = [p_ for n, p_ in model.named_parameters() if p_.requires_grad and not n.startswith("df_head.")]
    groups = [{"params": base}]
    if head:
        groups.append({"params": head, "weight_decay": 0.0, "lr": cfg.learning_rate * cfg.df_head_lr_mult})
    optimizer = torch.optim.AdamW(groups, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    # the trainable parameters in order (the EMA shards follow it; scripts/merge_ema.py reads it)
    ema_keys = [[n, list(p_.shape)] for n, p_ in model.named_parameters() if p_.requires_grad]

    train_dataset = DroidWindows(cfg, split="train")

    def seed_worker(_):
        if hasattr(train_dataset.reader, "prewarm"):
            train_dataset.reader.prewarm()
        s = torch.initial_seed() % 2**32
        np.random.seed(s)
        random.seed(s)

    dl_kw = dict(batch_size=cfg.train_batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    if cfg.num_workers > 0:
        dl_kw.update(persistent_workers=True, prefetch_factor=cfg.prefetch_factor, worker_init_fn=seed_worker)
    train_dataloader = torch.utils.data.DataLoader(train_dataset, **dl_kw)

    for p_ in model.parameters():          # FSDP's sharded state dict needs contiguous parameters
        if not p_.data.is_contiguous():
            p_.data = p_.data.contiguous()
    model, optimizer, train_dataloader = accelerator.prepare(model, optimizer, train_dataloader)

    trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
    ema = EMAModuleWrapper(trainable, decay=cfg.ema_decay, device=accelerator.device)
    global_step = int(cfg.init_step)
    resume = latest_checkpoint(cfg.output_dir)
    if resume is not None:
        accelerator.load_state(resume)
        with open(os.path.join(resume, "metadata.json")) as f:
            global_step = int(json.load(f)["global_step"])
        ema.load_state_dict(torch.load(os.path.join(resume, f"ema_rank{accelerator.process_index}.pt"),
                                       map_location=accelerator.device))
        if accelerator.is_main_process:
            print(f"[resume] {resume} (step {global_step})", flush=True)
    if accelerator.is_main_process:
        os.makedirs(cfg.output_dir, exist_ok=True)
        if cfg.wandb_project:
            accelerator.init_trackers(cfg.wandb_project, config={k: str(v) for k, v in vars(cfg).items()},
                                      init_kwargs={"wandb": {"name": os.path.basename(cfg.output_dir.rstrip('/'))}})

    total = cfg.train_batch_size * accelerator.num_processes * cfg.gradient_accumulation_steps
    epochs = math.ceil(cfg.max_train_steps * cfg.gradient_accumulation_steps * total / max(1, len(train_dataloader)))
    if accelerator.is_main_process:
        print(f"[train] {len(train_dataset)} windows, global batch {total}, steps {global_step} -> {cfg.max_train_steps}",
              flush=True)
    run_loss, run_logs = 0.0, {}
    for _ in range(epochs):
        for batch in train_dataloader:
            if global_step >= cfg.max_train_steps:
                break
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    loss, logs = model(batch)
                run_loss += accelerator.gather(loss.detach().repeat(cfg.train_batch_size)).mean().item() \
                    / cfg.gradient_accumulation_steps
                for k, v in logs.items():
                    g = accelerator.gather(v.detach().reshape(1).repeat(cfg.train_batch_size)).mean().item()
                    run_logs[k] = run_logs.get(k, 0.0) + g / cfg.gradient_accumulation_steps
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    gn = accelerator.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    run_logs["grad_norm"] = run_logs.get("grad_norm", 0.0) + float(gn)
                optimizer.step()
                optimizer.zero_grad()
                if accelerator.sync_gradients:
                    ema.step([p_ for p_ in model.parameters() if p_.requires_grad], global_step)
            if not accelerator.sync_gradients:
                continue
            global_step += 1
            if global_step % cfg.log_every == 0:
                payload = {"train_loss": run_loss / cfg.log_every, **{k: v / cfg.log_every for k, v in run_logs.items()}}
                accelerator.log(payload, step=global_step)
                if accelerator.is_main_process:
                    print(f"[loss] step={global_step} " + " ".join(f"{k}={v:.5f}" for k, v in payload.items()),
                          flush=True)
                run_loss, run_logs = 0.0, {}
            if global_step % cfg.checkpointing_steps == 0 or global_step >= cfg.max_train_steps:
                ckpt = os.path.join(cfg.output_dir, f"checkpoint-{global_step}")
                accelerator.save_state(ckpt)
                torch.save(ema.state_dict(), os.path.join(ckpt, f"ema_rank{accelerator.process_index}.pt"))
                if accelerator.is_main_process:
                    with open(os.path.join(ckpt, "metadata.json"), "w") as f:
                        json.dump({"global_step": global_step, "global_batch": total,
                                   "mixed_precision": cfg.mixed_precision}, f, indent=2)
                    with open(os.path.join(ckpt, "ema_keys.json"), "w") as f:
                        json.dump(ema_keys, f)
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    open(os.path.join(ckpt, "_COMPLETE"), "w").close()
                    print(f"[ckpt] {ckpt}", flush=True)
        if global_step >= cfg.max_train_steps:
            break
    accelerator.end_training()


if __name__ == "__main__":
    main()
