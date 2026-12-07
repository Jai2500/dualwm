# Third-party code, models and data

## Code included in this repository

- **Ctrl-World** (MIT License, Copyright (c) 2025 Tsinghua University). The world model
  (`dualwm/models/world_model.py`: the action encoder and the training objective), the
  action-conditioned UNet (`dualwm/models/unet_spatio_temporal_condition.py`) and the vendored
  Stable Video Diffusion pipeline (`dualwm/models/pipeline_stable_video_diffusion.py`) build on
  the Ctrl-World code base. The MIT license of Ctrl-World is reproduced below.
- **Diffusers** (Apache License 2.0, Copyright The HuggingFace Team). The UNet and the vendored
  Stable Video Diffusion pipeline are derived from `diffusers` source files; their headers keep
  the original notice.

The DINO head implements the method of Dino Forcing (Ghosh et al.); no code from its reference
implementation is included. The planner's cross-entropy method is our own implementation of the
standard algorithm, configured as in the JEPA-WMs DROID protocol; no code from the JEPA-WMs
repository is included.

## Released model weights

The DualWM checkpoints (published separately on the Hugging Face Hub) are Derivative Works of Stable Video Diffusion
and are distributed under the Stability AI Community License, with its NOTICE file. Powered by Stability AI.

## Models and data used at run time (downloaded separately, under their own licenses)

- Stable Video Diffusion (`stabilityai/stable-video-diffusion-img2vid`): Stability AI license.
- CLIP ViT-B/32 (`openai/clip-vit-base-patch32`): MIT License.
- DINOv2 ViT-B/14 (`vit_base_patch14_dinov2.lvd142m`, via `timm`): Apache License 2.0.
- DROID dataset: CC BY 4.0.

---

Ctrl-World license:

```
MIT License

Copyright (c) 2025 Tsinghua University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
