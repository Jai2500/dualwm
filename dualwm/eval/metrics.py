"""Metrics of the generation evaluation. Generated frames are compared with the autoencoded real frames (the real
latents decoded by the same VAE), so no model is charged for the shared autoencoder.

Per frame and view: PSNR and SSIM (scikit-image, uint8), LPIPS (AlexNet), DISTS (torchmetrics), sharpness (|log| of the
ratio of the Laplacian variance to the real frame's). Distributional: FID on Inception-v3 pool features (torch-fidelity's
TF-compatible network) and FVD on I3D features of 16-frame clips (the StyleGAN-V TorchScript I3D), both as the Frechet
distance between Gaussian fits.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

FVD_CLIPS = {"early": (1, 17), "late": (25, 41)}       # 16-frame clips [a, b) of a 41-frame rollout (frame 0 = real)


def lapvar(x01):
    """(N, 3, H, W) in [0, 1] -> (N,) variance of the Laplacian of the grey image."""
    g = x01.float().mean(1, keepdim=True)
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=x01.device).view(1, 1, 3, 3)
    return F.conv2d(g, k).flatten(1).var(1)


def sharpness(pred01, real01):
    """|log lapvar(pred) - log lapvar(real)| per frame: 0 = as sharp as the real frame."""
    return (lapvar(pred01).clamp_min(1e-8).log() - lapvar(real01).clamp_min(1e-8).log()).abs()


def ssim_u8(real_u8, pred_u8):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(real_u8, pred_u8, data_range=255, channel_axis=2))


def psnr_u8(real_u8, pred_u8):
    from skimage.metrics import peak_signal_noise_ratio
    return float(peak_signal_noise_ratio(real_u8, pred_u8, data_range=255))


class FrameMetrics:
    """LPIPS (AlexNet; mean and spatial map) and DISTS networks on one device."""

    def __init__(self, device):
        import lpips
        from torchmetrics.functional.image.dists import DISTSNetwork
        self.dev = device
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.lpips_map = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device).eval()
        self.dists = DISTSNetwork().to(device).eval()

    @torch.no_grad()
    def per_frame(self, pred_u8, real_u8):
        """pred_u8, real_u8 (V, F, H, W, 3) uint8 -> dict of (V, F) arrays: psnr, ssim, lpips, dists."""
        V, Fr = pred_u8.shape[:2]
        out = {k: np.zeros((V, Fr), np.float32) for k in ("psnr", "ssim", "lpips", "dists")}
        p = torch.from_numpy(pred_u8).permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
        g = torch.from_numpy(real_u8).permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
        for v in range(V):
            out["lpips"][v] = self.lpips(p[v].to(self.dev), g[v].to(self.dev)).squeeze().detach().cpu().float().numpy()
            for f in range(Fr):
                out["psnr"][v, f] = psnr_u8(real_u8[v, f], pred_u8[v, f])
                out["ssim"][v, f] = ssim_u8(real_u8[v, f], pred_u8[v, f])
        pf = torch.from_numpy(pred_u8).to(self.dev).permute(0, 1, 4, 2, 3).float().flatten(0, 1) / 255
        gf = torch.from_numpy(real_u8).to(self.dev).permute(0, 1, 4, 2, 3).float().flatten(0, 1) / 255
        d = torch.cat([self.dists(x.clamp(0, 1), y.clamp(0, 1)) for x, y in zip(pf.split(32), gf.split(32))])
        out["dists"] = d.view(V, Fr).cpu().float().numpy()
        return out


class InceptionFeatures:
    """Inception-v3 pool features (2048-d) of uint8 frames, as used by FID."""

    def __init__(self, device, weights_path: str | None = None):
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        kw = {"feature_extractor_weights_path": weights_path} if weights_path else {}
        self.m = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"], **kw).to(device).eval()

    @torch.no_grad()
    def __call__(self, frames_u8):
        """(N, 3, H, W) uint8 tensor on the device -> (N, 2048)."""
        return torch.cat([self.m(x)[0] for x in frames_u8.split(64)])


class I3DFeatures:
    """I3D features (Kinetics-400, before the softmax) of 16-frame clips, as used by FVD."""

    def __init__(self, device, weights_path: str):
        self.dev = device
        self.m = torch.jit.load(weights_path, map_location=device).eval()

    @torch.no_grad()
    def __call__(self, clips_u8):
        """(B, T, H, W, 3) uint8 array -> (B, D): clips resized (bilinear) to 224 x 224, in [-1, 1]."""
        t = torch.from_numpy(clips_u8).to(self.dev).float() / 127.5 - 1.0
        B, T, H, W, _ = t.shape
        t = F.interpolate(t.permute(0, 1, 4, 2, 3).reshape(B * T, 3, H, W), size=(224, 224), mode="bilinear",
                          align_corners=False).reshape(B, T, 3, 224, 224).permute(0, 2, 1, 3, 4).contiguous()
        try:
            return self.m(t, rescale=False, resize=False, return_features=True).float().cpu().numpy()
        except Exception:
            return self.m(t).float().cpu().numpy()


def frechet_distance(x, y, device="cpu") -> float:
    """Frechet distance between Gaussian fits of x (n, D) and y (m, D), in float64; the trace term from symmetric
    eigendecompositions: tr sqrt(Sx^1/2 Sy Sx^1/2)."""
    X = torch.as_tensor(x, dtype=torch.float64, device=device)
    Y = torch.as_tensor(y, dtype=torch.float64, device=device)
    mx, my = X.mean(0), Y.mean(0)
    cx, cy = torch.cov(X.T), torch.cov(Y.T)
    ev, U = torch.linalg.eigh(cx)
    s = (U * ev.clamp_min(0).sqrt()) @ U.T
    m = s @ cy @ s
    tr = torch.linalg.eigvalsh((m + m.T) / 2).clamp_min(0).sqrt().sum()
    return float(((mx - my) ** 2).sum() + cx.trace() + cy.trace() - 2 * tr)


def chunk_of(frame: int, first: int = 5, stride: int = 4) -> int:
    """The chunk a frame of a stitched rollout belongs to: frames 0-4 are chunk 0, then 4 frames per chunk."""
    return 0 if frame < first else 1 + (frame - first) // stride
