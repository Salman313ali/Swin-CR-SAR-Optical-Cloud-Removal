# Third-party notices

This repository contains code adapted from the projects below. Each keeps its original license.

| Component | Files here | Source | License |
|---|---|---|---|
| Uformer | training/utility code (`utils/`, `options.py`, parts of `train/train.py` and `test/test.py`) | https://github.com/ZhendongWang6/Uformer | MIT, Copyright (c) 2022 Zhendong Wang (see `LICENSE`) |
| SwinIR | `network_swinir.py` (Swin Transformer backbone; modified for 5-channel SAR + RGB input, a global residual and a squeeze-and-excitation output head) | https://github.com/JingyunLiang/SwinIR | Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0 |
| DISTS | `train/DISTS_pt.py`, `train/weights.pt` | https://github.com/dingkeyan93/DISTS | MIT, Copyright (c) 2020 Keyan Ding |
| Gradual warmup scheduler | `warmup_scheduler/` | https://github.com/ildoonet/pytorch-gradual-warmup-lr | MIT |

The SEN12MS-CR dataset is not included; download it from its official page and follow its terms of use.
