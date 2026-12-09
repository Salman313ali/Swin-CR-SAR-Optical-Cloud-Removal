# Keep all your imports at the top
import os
import sys
import multiprocessing
import argparse
import psutil

 # add dir
dir_name = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(dir_name,'../dataset/'))
sys.path.append(os.path.join(dir_name,'..'))
print(sys.path)
print(dir_name)
import utils
import options
import gc

# In train_cloud.py
from dataset.dataset_decloud import *
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from natsort import natsorted
import glob
import random
import time
import numpy as np
from einops import rearrange, repeat
import datetime
from pdb import set_trace as stx
from losses import CharbonnierLoss, CombinedLoss
from tqdm import tqdm 
from warmup_scheduler import GradualWarmupScheduler
from torch.optim.lr_scheduler import StepLR
from timm.utils import NativeScaler
from network_swinir import SwinIR

def print_memory_stats(phase=""):
    print(f"\n=== Memory Stats ({phase}) ===")
    print(f"Reserved memory: {torch.cuda.memory_reserved() / 1e9:.2f}GB")
    print(f"Allocated memory: {torch.cuda.memory_allocated() / 1e9:.2f}GB")
    print(f"Peak reserved memory: {torch.cuda.max_memory_reserved() / 1e9:.2f}GB")
    print(f"Peak allocated memory: {torch.cuda.max_memory_allocated() / 1e9:.2f}GB")
    print("===========================\n")

def print_cpu_memory(epoch=None):
    process = psutil.Process(os.getpid())
    mem_mb = process.memory_info().rss / (1024 ** 2)  # Convert bytes to MB
    print(f"[Epoch {epoch}] CPU Memory Usage: {mem_mb:.2f} MB")

def main():
     # Set maximum CPU and CUDA optimization
    num_cpu_cores = multiprocessing.cpu_count()
    torch.set_num_threads(num_cpu_cores)
    torch.set_num_interop_threads(num_cpu_cores)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ######### parser ###########
    opt = options.Options().init(argparse.ArgumentParser(description='Cloud Removal')).parse_args()
    print(opt)

    ######### Set GPUs ###########
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
    # Add to main():
    torch.backends.cudnn.benchmark = True

    # Set Seeds
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)

    ######### Model ###########
    model_restoration = SwinIR(
        upscale=1, in_chans=5, img_size=256, window_size=8,
                        img_range=1., depths=[6,6,6,6], embed_dim=180,
                        num_heads=[6,6,6,6],
                        mlp_ratio=2, upsampler='pixelshuffle', resi_connection='3conv'
    )

    ######### Optimizer ###########
    start_epoch = 1
    if opt.optimizer.lower() == 'adam':
        optimizer = optim.Adam(model_restoration.parameters(), lr=opt.lr_initial, betas=(0.9, 0.999),eps=1e-8, weight_decay=opt.weight_decay)
    elif opt.optimizer.lower() == 'adamw':
        optimizer = optim.AdamW(model_restoration.parameters(), lr=opt.lr_initial, betas=(0.9, 0.999),eps=1e-8, weight_decay=opt.weight_decay)
    else:
        raise Exception("Error optimizer...")

    ######### DataParallel ###########
    if torch.cuda.device_count() > 1:
        print("Using GPUs:", torch.cuda.device_count())
        model_restoration = nn.DataParallel(model_restoration)
    # model_restoration = model_restoration.half()
    model_restoration.cuda()
    print_memory_stats("After model init")

    ######### Scheduler ###########
    if opt.warmup:
        print("Using warmup and cosine strategy!")
        warmup_epochs = opt.warmup_epochs
        scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, opt.nepoch-warmup_epochs, eta_min=1e-6)
        scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=warmup_epochs, after_scheduler=scheduler_cosine)
        scheduler.step()
    else:
        step = 7
        print("Using StepLR,step={}!".format(step))
        scheduler = StepLR(optimizer, step_size=step, gamma=0.5)
        scheduler.step()

    ######### Resume ###########
    if opt.resume:
        path_chk_rest = opt.pretrain_weights
        print("Resume from "+path_chk_rest)
        utils.load_checkpoint(model_restoration,path_chk_rest)
        start_epoch = utils.load_start_epoch(path_chk_rest) + 1
        lr = utils.load_optim(optimizer, path_chk_rest)
        
        for i in range(1, start_epoch % step):
            scheduler.step()
        new_lr = scheduler.get_lr()[0]
        print('------------------------------------------------------------------------------')
        print("==> Resuming Training with learning rate:", new_lr)
        print('------------------------------------------------------------------------------')

    ######### Loss ###########
    criterion = CombinedLoss().cuda()

   ######### DataLoader ###########
    print('===> Loading datasets')
    train_dataset = get_training_data("split_data/train", Seasons.SUMMER.value)
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=opt.batch_size,
        shuffle=True, 
        num_workers=16,  # Limit workers to prevent overhead
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=16,
        drop_last=False  # Add this for better batch processing
    )

    val_dataset = get_validation_data("split_data/val", Seasons.SUMMER.value)
    val_loader = DataLoader(
        dataset=val_dataset, 
        batch_size=opt.batch_size, 
        shuffle=True,
        num_workers=16,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=16,
        drop_last=False 
    )
        
    ######### train ###########
    print_memory_stats("After vakidation")
    print('===> Start Epoch {} End Epoch {}'.format(start_epoch,opt.nepoch))
    best_psnr = 0
    best_epoch = 0
    best_iter = 0
    eval_now = len(train_loader)
    print("\nEvaluation after every {} Iterations !!!\n".format(eval_now))

    loss_scaler = NativeScaler()
    len_valset = val_dataset.__len__()
    # model_restoration = model_restoration.to('cuda')
    for epoch in range(start_epoch, opt.nepoch + 1):
        print_memory_stats(f"Epoch {epoch}")
        model_restoration.train()
        epoch_start_time = time.time()
        epoch_sum_loss = 0
        epoch_l1_loss = 0
        epoch_lpips_loss=0
        progress_bar = tqdm(train_loader, 
                          desc=f'Epoch [{epoch}/{opt.nepoch}]',
                          ncols=150,
                          leave=True)
        
        for i, (sar, cloudy, clear,_) in enumerate(progress_bar):
             # More memory efficient
            sar, cloudy, clear = sar.cuda(non_blocking=True), cloudy.cuda(non_blocking=True), clear.cuda(non_blocking=True)

            with torch.cuda.amp.autocast(dtype=torch.float16):
                restored = model_restoration(sar, cloudy)
                loss = criterion(restored, clear)
                sum_loss = loss[0]+loss[1]


            # if (i + 1) % accumulation_steps == 0:
            loss_scaler(sum_loss, optimizer, parameters=model_restoration.parameters())
            optimizer.zero_grad(set_to_none=True) 
            # optimizer.zero_grad()
            # Scale loss and backward pass

            epoch_sum_loss += sum_loss.item()
            epoch_l1_loss += loss[1].item()
            epoch_lpips_loss += loss[0].item()

            # Update progress bar
            progress_bar.set_postfix({
                'L1 L': f'{epoch_l1_loss/(i+1):.5f}',
                'Lpips L': f'{epoch_lpips_loss/(i+1):.5f}',
                'LR': f'{scheduler.get_lr()[0]:.7f}'
            })

            del sar, cloudy, clear, restored, loss, sum_loss

            #### Evaluation ####
            if (i+1)%eval_now==0 and i>0:
                model_restoration.eval()
                psnr_val_rgb = []
                with torch.no_grad():
                    for ii, data in enumerate((val_loader), 0):
                        # Unpack validation data
                        sar, cloudy, clear, _ = data
                        sar, cloudy, clear = sar.cuda(non_blocking=True), cloudy.cuda(non_blocking=True), clear.cuda(non_blocking=True)
                        
                        with torch.cuda.amp.autocast(dtype = torch.float16):
                            restored = model_restoration(sar, cloudy)
                        psnr_val_rgb.append(utils.batch_PSNR(restored, clear, False).item())
                        del restored, sar,cloudy,clear, data
                        

                    psnr_val_rgb = sum(psnr_val_rgb)/len_valset
                    
                    if psnr_val_rgb > best_psnr:
                        best_psnr = psnr_val_rgb
                        best_epoch = epoch
                        best_iter = i 
                        torch.save({'epoch': epoch, 
                                'state_dict': model_restoration.state_dict(),
                                'optimizer' : optimizer.state_dict()
                                }, os.path.join("saved_models/","model_best_full_summer_all.pth"))

                    print("[Ep %d it %d\t PSNR: %.4f\t] ----  [best_Ep %d best_it %d Best_PSNR %.4f] " % 
                        (epoch, i, psnr_val_rgb, best_epoch, best_iter, best_psnr))
                    model_restoration.train()
        progress_bar.close()
        del progress_bar
        torch.cuda.empty_cache()
        gc.collect()            
        scheduler.step()
        
        print("------------------------------------------------------------------")
        print("Epoch: {}\tTime: {:.4f}\tLoss: {:.4f}\tLearningRate {:.6f}".format(epoch, time.time()-epoch_start_time,epoch_sum_loss, scheduler.get_lr()[0]))
        print("------------------------------------------------------------------")
        print_memory_stats("After model init")

        torch.save({'epoch': epoch, 
                    'state_dict': model_restoration.state_dict(),
                    'optimizer' : optimizer.state_dict()
                    }, os.path.join("saved_models/","model_latest_full_summer_all.pth"))   

        if epoch%opt.checkpoint == 0:
            torch.save({'epoch': epoch, 
                        'state_dict': model_restoration.state_dict(),
                        'optimizer' : optimizer.state_dict()
                        }, os.path.join("saved_models/","model_summer_full_epoch_{}.pth".format(epoch))) 
    print("Now time is : ",datetime.datetime.now().isoformat())

if __name__ == '__main__':
    # Initialize multiprocessing
    multiprocessing.freeze_support()
    main()