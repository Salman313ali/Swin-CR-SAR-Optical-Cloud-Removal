# Swin-CR: SAR-Optical Fusion for Cloud Removal in Sentinel-2 Imagery

Final Year Project: a transformer model that removes clouds from Sentinel-2 optical images by fusing them with co-registered Sentinel-1 SAR images. Radar passes through clouds, so the SAR image tells the model what lies under them.

The model is built on **SwinIR** (Swin Transformer for image restoration) and trained on the **SEN12MS-CR** dataset.

> Research funded by **SUPARCO**. Supervised by **Prof. Dr. Raazia Sosan Waseem**. A paper based on this work is in preparation.

---

## How it works

```
Sentinel-1 SAR (VV, VH)  ─┐
                          ├─ concat (5 ch) ─► conv ─► Swin Transformer blocks (RSTB × 4) ─► conv ─► decloud head ─┐
Cloudy Sentinel-2 (RGB) ──┘                                                                                    │
           └──────────────────────────────── residual (+) ◄────────────────────────────────────────────────────┘
                                                     │
                                                     ▼
                                       Cloud-free RGB estimate
```

- **Input:** 2 SAR bands (VV, VH) + 3 cloudy optical bands (R, G, B) stacked into 5 channels, 256 × 256 patches.
- **Backbone:** SwinIR with 4 residual Swin Transformer groups (depth 6 each), embedding dim 180, 6 heads, window size 8.
- **Output:** the model predicts a correction that is added back to the cloudy RGB input (global residual), clamped to [0, 1].
- **Loss:** Charbonnier (robust L1) + **DISTS** perceptual loss. LPIPS and TV losses are implemented in `train/losses.py` and can be switched on.
- **Training:** AdamW (lr 1e-4, weight decay 0.05), StepLR or warmup + cosine, mixed precision (fp16), multi-GPU via `DataParallel`. The best checkpoint is chosen by validation PSNR.
- **Evaluation:** PSNR and SSIM on the RGB output; restored images are saved as PNG and GeoTIFF.

### Preprocessing (`dataset/dataset_decloud.py`)
- SAR: VV clipped to [-25, 0] dB, VH clipped to [-32.5, 0] dB, both scaled to [0, 1].
- Optical: reflectance clipped to [0, 10000], divided by 5000 and clipped to [0, 1].
- Seasons supported: spring, summer, fall, winter (`Seasons` enum). The released training script uses the **summer** split (`ROIs1868_summer`).

---

## Repository layout

```
├── network_swinir.py          # SwinIR adapted for SAR + optical fusion (5-channel input, decloud head)
├── dataset/dataset_decloud.py # SEN12MS-CR loader (S1, S2 cloudy, S2 clear) and normalisation
├── train/
│   ├── train_decloud_copy.py  # main training script
│   ├── losses.py              # Charbonnier, DISTS, LPIPS, TV and combined loss
│   ├── DISTS_pt.py            # DISTS perceptual metric (PyTorch)
│   └── weights.pt             # pretrained DISTS alpha/beta weights
├── test/test_decloud2.py      # evaluation: PSNR/SSIM + saves PNG and GeoTIFF outputs
├── options.py                 # command-line options
├── utils/                     # checkpoint loading, image I/O, PSNR/SSIM helpers
├── warmup_scheduler/          # gradual warmup LR scheduler
└── model.py, test/test_*.py, script/  # original Uformer code from the base codebase (denoising/deblurring)
```

---

## Setup

```bash
git clone https://github.com/Salman313ali/Swin-CR-SAR-Optical-Cloud-Removal.git
cd Swin-CR-SAR-Optical-Cloud-Removal
pip install -r requirements.txt
```
A CUDA GPU is required for training.

### Data
Download **SEN12MS-CR** from the [TUM mediaTUM page](https://mediatum.ub.tum.de/1554803) and split it into train / val / test folders, keeping the original season layout:

```
split_data/
├── train/ROIs1868_summer/
│   ├── ROIs1868_summer_s1/s1_<scene>/ROIs1868_summer_s1_<scene>_p<patch>.tif
│   ├── ROIs1868_summer_s2/s2_<scene>/...
│   └── ROIs1868_summer_s2_cloudy/s2_cloudy_<scene>/...
├── val/...
└── test/...
```

---

## Training

Run from the repository root:

```bash
python train/train_decloud_copy.py --batch_size 2 --nepoch 250 --optimizer adamw --lr_initial 1e-4 --warmup
```
Checkpoints are written to `saved_models/` (`model_best_full_summer_all.pth`, `model_latest_full_summer_all.pth`, and one every `--checkpoint` epochs). Add `--resume --pretrain_weights <path>` to continue a run.

## Evaluation

```bash
python test/test_decloud2.py \
  --input_dir split_data/test \
  --result_dir results/summer \
  --weights saved_models/model_best_full_summer_all.pth
```
Prints average PSNR / SSIM and writes them to `results/summer/psnr_ssim.txt`, along with the restored PNG and GeoTIFF images.

---

## Results

Trained checkpoints and the full result sets (restored images and metrics) are kept outside this repository because of their size (≈2.6 GB). They are available on request.

---

## Acknowledgements

This code builds on:
- [SwinIR](https://github.com/JingyunLiang/SwinIR): Liang et al., *SwinIR: Image Restoration Using Swin Transformer*, ICCVW 2021
- [Uformer](https://github.com/ZhendongWang6/Uformer): Wang et al., *Uformer: A General U-Shaped Transformer for Image Restoration*, CVPR 2022 (training and utility code, MIT License)
- [DISTS](https://github.com/dingkeyan93/DISTS): Ding et al., *Image Quality Assessment: Unifying Structure and Texture Similarity*, TPAMI 2020
- [SEN12MS-CR](https://patricktum.github.io/cloud_removal/sen12mscr/): Ebel et al., *Multisensor Data Fusion for Cloud Removal in Global and All-Season Sentinel-2 Imagery*, IEEE TGRS 2020

## Author
**Salman Ali**: [GitHub](https://github.com/Salman313ali) · salman313ali@gmail.com

## License
Released under the MIT License (see `LICENSE`), inherited from the Uformer base code. Third-party components keep their original licenses.
