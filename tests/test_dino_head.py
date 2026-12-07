"""CPU checks of the DINO head (no pretrained weights needed): pytest tests/"""
import torch

from dualwm.models.dino_head import (DINO_DIM, PYR_TAP_CHANNELS, DinoPyramidHead, conf_cos_loss, df_input, ln_cells,
                                     pyr_readout)


def _feats(B, F_all, VH=72, W=40):
    sizes = {"up0": (VH // 4, W // 4), "up1": (VH // 2, W // 2), "up2": (VH, W), "up3": (VH, W)}
    return {t: torch.randn(B * F_all, c, *sizes[t]) for t, c in PYR_TAP_CHANNELS.items()}


def test_readout_shapes():
    torch.manual_seed(0)
    head = DinoPyramidHead(view_h=24, gate_views=(0, 1))
    p, s = pyr_readout(head, _feats(2, 11), 11, 6, ctx=torch.randn(2, DINO_DIM, 72, 40))
    assert p.shape == (2, 5, DINO_DIM, 72, 40) and s.shape == (2, 5, 1, 72, 40)
    assert head.gate_stats.shape == (3,)
    assert float(head.gate_stats[2]) < 1e-6          # the wrist view's gate is closed


def test_gate_without_context_is_identity():
    torch.manual_seed(0)
    head = DinoPyramidHead(view_h=24, gate_views=(0, 1))
    f = _feats(1, 11)
    p0, _ = pyr_readout(head, f, 11, 6, ctx=None)
    head.gate = None
    p1, _ = pyr_readout(head, f, 11, 6, ctx=torch.randn(1, DINO_DIM, 72, 40))
    assert torch.allclose(p0, p1)


def test_confidence_starts_at_two_and_loss():
    head = DinoPyramidHead(view_h=24)
    p, s = pyr_readout(head, _feats(1, 11), 11, 6)
    assert torch.all(s == 0)                           # kappa = 1 + exp(0) = 2 at init
    loss, cos, kappa = conf_cos_loss(p, p.detach(), s)
    assert abs(float(cos) - 1) < 1e-5 and abs(float(kappa) - 2) < 1e-6
    assert abs(loss.item() + float(torch.log(torch.tensor(2.0)))) < 1e-4


def test_feedback_block_layout():
    f = ln_cells(torch.randn(1, 5, DINO_DIM + 1, 72, 40))
    blk = df_input(f, 11, 6, torch.float32)
    assert blk.shape == (1, 11, DINO_DIM + 1, 72, 40) and torch.all(blk[:, :6] == 0)
