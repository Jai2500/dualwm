"""Sampling for the generation evaluation: one chunk from a real context, and K-chunk rollouts that feed the model its
own frames."""
from __future__ import annotations

import torch

from dualwm.models.sampler import encode_actions, sample_window

CHUNK = 5          # frames per window: the current frame and 4 new frames
STRIDE = 4         # new frames per chunk


def _sample(model, current, history, action_hidden, *, feedback, band, steps, guidance, dino_history, oracle=None):
    """sample_window with the evaluation's settings; feedback "oracle" feeds the real window's DINO features."""
    kw = {"oracle_features": oracle} if feedback == "oracle" else {}
    return sample_window(model, current, history, action_hidden, num_frames=CHUNK, num_inference_steps=steps,
                         min_guidance_scale=guidance[0], max_guidance_scale=guidance[1], feedback=feedback, band=band,
                         dino_history=dino_history, **kw)


@torch.no_grad()
def sample_one_chunk(model, window: dict, *, feedback="damped", band=(1.0, 20.0), steps=50, guidance=(1.0, 2.0),
                     dino_history=None, device="cuda", dtype=torch.bfloat16):
    """One sample of the window's chunk from its real context. -> (predicted latents (1, 5, 4, VH, W), real latents of the
    same frames). dino_history: the history frames' DINO features (model.dino_history), computed once per window."""
    nh = model.num_history
    lat = window["latent"][None].to(device=device, dtype=dtype)
    act = window["action"][None].to(device=device, dtype=dtype)
    hist, cur = lat[:, :nh], lat[:, nh]
    ah = encode_actions(model, act, [window["text"]])
    oracle = model.dino_targets(lat[:, nh:nh + CHUNK]).float() if feedback == "oracle" else None
    out = _sample(model, cur, hist, ah, feedback=feedback, band=band, steps=steps, guidance=guidance,
                  dino_history=dino_history, oracle=oracle)
    return out.latents, lat[:, nh:nh + CHUNK]


@torch.no_grad()
def rollout(model, window: dict, n_chunks: int = 10, *, feedback="damped", band=(1.0, 20.0), steps=50,
            guidance=(1.0, 2.0), device="cuda", dtype=torch.bfloat16):
    """A K-chunk rollout from the window's real context.

    The context of every chunk is the six entries before the current frame in a buffer that starts with the real
    history and current frame and receives the last generated frame of each chunk; their DINO history is the DINO
    features of each buffer frame decoded alone (generated frames included). The actions are the recorded ones.
    -> (predicted latents (1, 1 + 4K, 4, VH, W), real latents of the same frames)."""
    nh = model.num_history
    lat = window["latent"][None].to(device=device, dtype=dtype)
    act = window["action"][None].to(device=device, dtype=dtype)
    text = [window["text"]]
    buf_f = [lat[:, i] for i in range(nh + 1)]                    # history frames and the current frame
    buf_a = [act[:, i] for i in range(nh + 1)]
    buf_dino = [None] * (nh + 1)
    hidx = list(range(-(nh + 1), -1))                             # the six entries before the current frame

    def dino(i):
        if buf_dino[i] is None:
            buf_dino[i] = model.dino_history(buf_f[i][:, None].to(dtype))[:, 0]
        return buf_dino[i]

    chunks = []
    for step in range(int(n_chunks)):
        cur_i = nh + step * STRIDE
        if cur_i + CHUNK > act.shape[1]:
            break
        hist = torch.stack([buf_f[i] for i in hidx], dim=1)
        aw = torch.cat([torch.stack([buf_a[i] for i in hidx], dim=1), act[:, cur_i:cur_i + CHUNK]], dim=1)
        ah = encode_actions(model, aw, text)
        dh = torch.stack([dino(i) for i in hidx], dim=1) if model.df_head is not None else None
        oracle = model.dino_targets(lat[:, cur_i:cur_i + CHUNK]).float() if feedback == "oracle" else None
        out = _sample(model, buf_f[-1], hist, ah, feedback=feedback, band=band, steps=steps, guidance=guidance,
                      dino_history=dh, oracle=oracle)
        chunks.append(out.latents)
        nxt = nh + (step + 1) * STRIDE
        buf_f.append(out.latents[:, -1])
        buf_dino.append(None)
        buf_a.append(act[:, min(nxt, act.shape[1] - 1)])
    if not chunks:
        raise RuntimeError("the window is too short for one chunk")
    pred = torch.cat([chunks[0]] + [c[:, 1:] for c in chunks[1:]], dim=1)
    return pred, lat[:, nh:nh + pred.shape[1]]
