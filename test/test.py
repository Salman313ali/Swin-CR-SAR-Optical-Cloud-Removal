"""Evaluate a trained Swin-CR checkpoint on the SEN12MS-CR test split.

Reports mean PSNR / SSIM on the RGB output and saves each restored patch
as PNG and GeoTIFF in --result_dir.

Example:
    python test/test.py --input_dir split_data/test --result_dir results/summer \
        --weights saved_models/model_best_full_summer_all.pth
"""
import os
import sys
import math
import argparse
import multiprocessing

import numpy as np
import torch
import rasterio
from torch.utils.data import DataLoader
from tqdm import tqdm
from skimage import img_as_ubyte
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity

dir_name = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(dir_name, '..'))

import utils
from dataset.dataset_decloud import Seasons, get_test_data
from network_swinir import SwinIR

parser = argparse.ArgumentParser(description='Swin-CR evaluation on SEN12MS-CR')
parser.add_argument('--input_dir', default='split_data/test', type=str,
                    help='Root of the test split (contains ROIs*_<season>/ folders)')
parser.add_argument('--result_dir', default='results/summer', type=str,
                    help='Where restored images and psnr_ssim.txt are written')
parser.add_argument('--weights', default='saved_models/model_best_full_summer_all.pth', type=str,
                    help='Path to the trained checkpoint')
parser.add_argument('--season', default='summer', type=str,
                    choices=['spring', 'summer', 'fall', 'winter'], help='SEN12MS-CR season to evaluate')
parser.add_argument('--gpus', default='0', type=str, help='CUDA_VISIBLE_DEVICES')
args = parser.parse_args()

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

utils.mkdir(args.result_dir)

test_dataset = get_test_data(args.input_dir, Seasons[args.season.upper()].value)
test_loader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False,
                         num_workers=0, drop_last=False, pin_memory=True)

# Same configuration as train/train.py (2 SAR + 3 RGB input channels are set inside SwinIR).
model_restoration = SwinIR(
    upscale=1, img_size=256, window_size=8,
    img_range=1., depths=[6, 6, 6, 6], embed_dim=180,
    num_heads=[6, 6, 6, 6],
    mlp_ratio=2, upsampler='pixelshuffle', resi_connection='3conv'
)

utils.load_checkpoint(model_restoration, args.weights)
print("===> Testing using weights:", args.weights)

model_restoration.cuda()
model_restoration.eval()


def expand2square(timg, factor=16.0):
    """Zero-pad an image to a square multiple of `factor`; returns the image and a validity mask."""
    _, _, h, w = timg.size()
    X = int(math.ceil(max(h, w) / float(factor)) * factor)
    img = torch.zeros(1, 3, X, X).type_as(timg)
    mask = torch.zeros(1, 1, X, X).type_as(timg)
    img[:, :, ((X - h)//2):((X - h)//2 + h), ((X - w)//2):((X - w)//2 + w)] = timg
    mask[:, :, ((X - h)//2):((X - h)//2 + h), ((X - w)//2):((X - w)//2 + w)].fill_(1)
    return img, mask


def save_tiff(path: str, image: np.ndarray):
    """Save a (C, H, W) image in [0, 1] as a GeoTIFF."""
    if image.ndim == 3 and image.shape[0] != 3:  # (H, W, C) -> (C, H, W)
        image = np.transpose(image, (2, 0, 1))
    with rasterio.open(
        path, 'w', driver='GTiff',
        height=image.shape[1], width=image.shape[2],
        count=image.shape[0], dtype=image.dtype
    ) as dst:
        dst.write(image)


if __name__ == '__main__':
    multiprocessing.freeze_support()

    with torch.no_grad():
        psnr_val_rgb = []
        ssim_val_rgb = []

        for sar, cloudy, clear, metadata in tqdm(test_loader):
            rgb_gt = clear.numpy().squeeze().transpose((1, 2, 0))

            # SEN12MS-CR patches are 256x256, so this padding is a no-op there;
            # it only matters for other input sizes. SAR is not padded.
            cloudy_padded, mask = expand2square(cloudy.cuda(), factor=128)
            rgb_restored = model_restoration(sar.cuda(), cloudy_padded)

            rgb_restored = torch.masked_select(rgb_restored, mask.bool()).reshape(
                1, 3, cloudy.shape[2], cloudy.shape[3])
            rgb_restored = torch.clamp(rgb_restored, 0, 1).cpu().numpy().squeeze().transpose((1, 2, 0))

            psnr = peak_signal_noise_ratio(rgb_gt, rgb_restored, data_range=1.0)
            min_dim = min(rgb_gt.shape[0], rgb_gt.shape[1])
            win_size = min(7, min_dim - (min_dim % 2) + 1)  # odd window for small images
            ssim = structural_similarity(rgb_gt, rgb_restored, win_size=win_size,
                                         channel_axis=2, data_range=1.0)
            psnr_val_rgb.append(psnr)
            ssim_val_rgb.append(ssim)

            filename = metadata['filename'][0]  # batch_size=1
            utils.save_img(os.path.join(args.result_dir, f"{filename}.png"), img_as_ubyte(rgb_restored))
            save_tiff(os.path.join(args.result_dir, f"{filename}.tif"), np.transpose(rgb_restored, (2, 0, 1)))

        mean_psnr = sum(psnr_val_rgb) / len(psnr_val_rgb)
        mean_ssim = sum(ssim_val_rgb) / len(ssim_val_rgb)
        print(f"Evaluated {len(psnr_val_rgb)} patches. Results saved in: {args.result_dir}")
        print(f"Average PSNR: {mean_psnr:.4f}, Average SSIM: {mean_ssim:.4f}")

        with open(os.path.join(args.result_dir, 'psnr_ssim.txt'), 'a') as f:
            f.write(f"\nWeights: {args.weights}\nSeason: {args.season}\n")
            f.write(f"Average PSNR: {mean_psnr:.4f}, Average SSIM: {mean_ssim:.4f}\n")
            f.write("-" * 50 + "\n")
