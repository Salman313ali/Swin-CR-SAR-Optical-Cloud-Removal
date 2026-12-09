import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torch.utils.data import Dataset
import numpy as np
from enum import Enum
import os
from glob import glob
import rasterio
from typing import List, Tuple, Optional
from skimage.restoration import denoise_bilateral

class S1Bands(Enum):
    VV = 1
    VH = 2
    ALL = [VV,VH]
    NONE = []

class S2Bands(Enum):
    B01 = 1
    B02 = 2  # Blue
    B03 = 3  # Green
    B04 = 4  # Red
    B05 = 5
    B06 = 6
    B07 = 7
    B08 = 8
    B08A = 9
    B09 = 10
    B10 = 11
    B11 = 12
    B12 = 13
    RGB = [B04, B03, B02]  # RGB in standard order: Red, Green, Blue
    ALL = [B01, B02, B03, B04, B05, B06, B07, B08, B08A, B09, B10, B11, B12]
    NONE = []

class Seasons(Enum):
    SPRING = "ROIs1158_spring"
    SUMMER = "ROIs1868_summer"
    FALL = "ROIs1970_fall"
    WINTER = "ROIs2017_winter"
    ALL = [SPRING, SUMMER, FALL, WINTER]

class CloudRemovalDataset(Dataset):
    """Dataset for cloud removal that loads and concatenates SAR and optical images"""
    def __init__(self, base_dir: str, season: str, transform=None):
        super(CloudRemovalDataset, self).__init__()
        
        self.base_dir = base_dir
        self.season = Seasons(season)
        self.transform = transform
        
        # Initialize scene and patch lists
        self.samples = self._get_all_samples()
        print(f"Found {len(self.samples)} samples in {season} season")
    
    def _get_sensor_path(self, sensor: str) -> str:
        """Helper method to get the correct sensor path"""
        season_str = self.season.value
        if sensor == "s2_cloudy":
            return os.path.join(self.base_dir, season_str, f"{season_str}_s2_cloudy")
        return os.path.join(self.base_dir, season_str, f"{season_str}_{sensor}")
    
    def _load_image(self, scene_id: int, patch_id: int, sensor: str, bands) -> np.ndarray:
        """Load and preprocess an image"""
        try:
            season_str = self.season.value
            if sensor == "s2_cloudy":
                path = os.path.join(self._get_sensor_path(sensor),
                                f"s2_cloudy_{scene_id}",
                                f"{season_str}_s2_cloudy_{scene_id}_p{patch_id}.tif")
            else:
                path = os.path.join(self._get_sensor_path(sensor),
                                f"{sensor}_{scene_id}",
                                f"{season_str}_{sensor}_{scene_id}_p{patch_id}.tif")
                
            with rasterio.open(path) as src:
                # Extract band indices correctly
                if isinstance(bands, list):
                    band_indices = [b.value for b in bands]  # For RGB bands
                else:
                    band_indices = [bands.value]  # For single band (SAR)-
                    
                # Read each band separately and stack them
                if len(band_indices) > 1:
                    img = np.stack([src.read(idx) for idx in band_indices])
                else:
                    img = src.read(band_indices[0])
                
            # Convert to float32 and normalize
            img = img.astype(np.float32)
            
            # Specific normalization for SAR data
            if sensor == "s1":  # SAR image normalization (e.g., Sentinel-1)
                img[0] = np.clip(img[0], -25,0)
                img[0] = (img[0] + 25) / 25
                img[1] = np.clip(img[1], -32.5,0)
                img[1] = (img[1] + 32.5) / 32.5
                # result = 2* np.abs(np.real(img[0] * img[1]))
                # return result
                # img = denoise_bilateral(img, sigma_color=0.05, sigma_spatial=5)
            else:  # RGB image normalization (e.g., Sentinel-2)
                img = np.clip(img, 0, 10000)
                img = np.clip((img/5000),0,1)          
            return img
            
        except Exception as e:
            print(f"Error in _load_image:")
            print(f"  Path: {path}")
            print(f"  Sensor: {sensor}")
            print(f"  Requested bands: {bands}")
            try:
                print(f"  Available bands: {src.indexes}")
            except:
                pass
            raise e

    def _get_all_samples(self) -> List[Tuple[int, int]]:
        """Get all valid (scene_id, patch_id) combinations"""
        s1_path = self._get_sensor_path("s1")
        samples = []
        
        scene_folders = glob(os.path.join(s1_path, "s1_*"))
        for scene_folder in scene_folders:
            scene_id = int(os.path.basename(scene_folder).split("_")[1])
            patch_files = glob(os.path.join(scene_folder, "*.tif"))
            
            for patch_file in patch_files:
                patch_id = int(os.path.basename(patch_file).split("_p")[-1].split(".")[0])
                
                # Verify all files exist
                s2_cloudy_file = os.path.join(
                    self._get_sensor_path("s2_cloudy"),
                    f"s2_cloudy_{scene_id}",
                    f"{self.season.value}_s2_cloudy_{scene_id}_p{patch_id}.tif"
                )
                s2_file = os.path.join(
                    self._get_sensor_path("s2"),
                    f"s2_{scene_id}",
                    f"{self.season.value}_s2_{scene_id}_p{patch_id}.tif"
                )
                
                if os.path.exists(s2_file) and os.path.exists(s2_cloudy_file):
                    samples.append((scene_id, patch_id))
        
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        scene_id, patch_id = self.samples[index]
        
        try:
            # Load SAR image (1 channel)
            sar = self._load_image(scene_id, patch_id, "s1", S1Bands.ALL)
            if len(sar.shape) == 2:
                sar = sar[np.newaxis, ...]  # Add channel dimension: (H,W) -> (1,H,W)
            
            # Load cloudy optical image (RGB)
            cloudy = self._load_image(scene_id, patch_id, "s2_cloudy", S2Bands.RGB)
            
            # Load clear optical image (RGB)
            clear = self._load_image(scene_id, patch_id, "s2", S2Bands.RGB)
            
            # Convert to torch tensorss
            # In dataset_decloud.py CloudRemovalDataset.__getitem__:
            sar = torch.from_numpy(sar)
            cloudy = torch.from_numpy(cloudy)
            clear = torch.from_numpy(clear)

             # ——— new: skip any sample with NaN/Inf ———
            if not (torch.isfinite(sar).all() and
                    torch.isfinite(cloudy).all() and
                    torch.isfinite(clear).all()):
                print(f"⚠️  Skipping sample idx={index} (scene={scene_id}, patch={patch_id}) due to non‑finite values")
                return self.__getitem__((index + 1) % len(self))
            # ————————————————————————————————
            
            metadata = {
                'scene_id': scene_id,
                'patch_id': patch_id,
                'season': self.season.value,
                'filename': f"{self.season.value}_s2_{scene_id}_p{patch_id}"
            }
            
            return sar, cloudy, clear, metadata
            
        except Exception as e:
            print(f"Error loading sample {index} (scene {scene_id}, patch {patch_id}): {str(e)}")
            return self.__getitem__((index + 1) % len(self))
        
class CloudRemovalTestDataset(Dataset):
    """Dataset for cloud removal testing that loads only SAR and cloudy images"""
    def __init__(self, base_dir: str, season: str, transform=None):
        super(CloudRemovalTestDataset, self).__init__()
        
        self.base_dir = base_dir
        self.season = Seasons(season)
        self.transform = transform
        
        # Initialize scene and patch lists
        self.samples = self._get_all_samples()
        print(f"Found {len(self.samples)} test samples in {season} season")
    
    def _get_sensor_path(self, sensor: str) -> str:
        """Helper method to get the correct sensor path"""
        season_str = self.season.value
        if sensor == "s2_cloudy":
            return os.path.join(self.base_dir, season_str, f"{season_str}_s2_cloudy")
        return os.path.join(self.base_dir, season_str, f"{season_str}_{sensor}")
    
    def _load_image(self, scene_id: int, patch_id: int, sensor: str, bands) -> np.ndarray:
        """Load and preprocess an image"""
        try:
            season_str = self.season.value
            if sensor == "s2_cloudy":
                path = os.path.join(self._get_sensor_path(sensor),
                                f"s2_cloudy_{scene_id}",
                                f"{season_str}_s2_cloudy_{scene_id}_p{patch_id}.tif")
            else:
                path = os.path.join(self._get_sensor_path(sensor),
                                f"{sensor}_{scene_id}",
                                f"{season_str}_{sensor}_{scene_id}_p{patch_id}.tif")
                
            with rasterio.open(path) as src:
                if isinstance(bands, list):
                    band_indices = [b.value for b in bands]
                else:
                    band_indices = [bands.value]
                    
                if len(band_indices) > 1:
                    img = np.stack([src.read(idx) for idx in band_indices])
                else:
                    img = src.read(band_indices[0])
                
            img = img.astype(np.float32)
            
            if sensor == "s1":  # SAR image normalization (e.g., Sentinel-1)
                img = np.clip(img, -25,0)
                img = (img + 25) / 25
            else:  # RGB image normalization (e.g., Sentinel-2)
                img = np.clip(img, 0, 10000)
                img = np.clip((img/5000),0,1)          
            return img
        except Exception as e:
            print(f"Error in _load_image:")
            print(f"  Path: {path}")
            print(f"  Sensor: {sensor}")
            print(f"  Requested bands: {bands}")
            raise e

    def _get_all_samples(self) -> List[Tuple[int, int]]:
        """Get all valid (scene_id, patch_id) combinations"""
        s1_path = self._get_sensor_path("s1")
        samples = []
        
        scene_folders = glob(os.path.join(s1_path, "s1_*"))
        for scene_folder in scene_folders:
            scene_id = int(os.path.basename(scene_folder).split("_")[1])
            patch_files = glob(os.path.join(scene_folder, "*.tif"))
            
            for patch_file in patch_files:
                patch_id = int(os.path.basename(patch_file).split("_p")[-1].split(".")[0])
                
                # Only verify s2_cloudy exists (no need for clear images in test)
                s2_cloudy_file = os.path.join(
                    self._get_sensor_path("s2_cloudy"),
                    f"s2_cloudy_{scene_id}",
                    f"{self.season.value}_s2_cloudy_{scene_id}_p{patch_id}.tif"
                )
                
                if os.path.exists(s2_cloudy_file):
                    samples.append((scene_id, patch_id))
        
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        scene_id, patch_id = self.samples[index]
        
        try:
            # Load SAR image (1 channel)
            sar = self._load_image(scene_id, patch_id, "s1", S1Bands.ALL)
            if len(sar.shape) == 2:
                sar = sar[np.newaxis, ...]
            
            # Load cloudy optical image (RGB)
            cloudy = self._load_image(scene_id, patch_id, "s2_cloudy", S2Bands.RGB)
            
            # Convert to torch tensors
            sar = torch.from_numpy(sar).pin_memory() if torch.cuda.is_available() else torch.from_numpy(sar)
            cloudy = torch.from_numpy(cloudy).pin_memory() if torch.cuda.is_available() else torch.from_numpy(cloudy)
            
            metadata = {
                'scene_id': scene_id,
                'patch_id': patch_id,
                'season': self.season.value,
                'filename': f"{self.season.value}_s2_{scene_id}_p{patch_id}"
            }
            
            return sar, cloudy, metadata
            
        except Exception as e:
            print(f"Error loading test sample {index} (scene {scene_id}, patch {patch_id}): {str(e)}")
            return self.__getitem__((index + 1) % len(self))

def get_test_data(base_dir: str, season: str):
    assert os.path.exists(base_dir), f"Test data directory {base_dir} does not exist"
    return CloudRemovalDataset(base_dir, season)

def get_training_data(base_dir: str, season: str):
    """Helper function to create training data loader"""
    assert os.path.exists(base_dir)
    return CloudRemovalDataset(base_dir, season)

def get_validation_data(base_dir: str, season: str):
    """Helper function to create validation data loader"""
    assert os.path.exists(base_dir)
    return CloudRemovalDataset(base_dir, season)

# import matplotlib.pyplot as plt
# import numpy as np
# from dataset_decloud import CloudRemovalDataset
# from tifffile import imread


# # Define parameters
# base_dir = "E:\\DHA_Suffa_Fusion\\test_data\\"  # Change this to your dataset path
# # index2 = "E:\\DHA_Suffa_Fusion\\code\\results2\\['ROIs1868_summer_s2_146_p30'].tif"
# season = Seasons.SUMMER.value 
# scene_id = 31# Change to the desired scene ID
# patch_id = 30# Change to the desired patch ID
# # scene_id = 95# Change to the desired scene ID
# # patch_id = 35# Change to the desired patch ID

# # Load dataset
# dataset = CloudRemovalDataset(base_dir, season)
# # dataset2 = CloudRemovalDataset(index2, season)

# # Find the index of the scene and patch
# index = next((i for i, (s, p) in enumerate(dataset.samples) if s == scene_id and p == patch_id), None)
# # print(index)
# # index3 = next((i for i, (s, p) in enumerate(dataset2.samples) if s == scene_id and p == patch_id), None)

# if index is not None:
#     # Get the sample
#     sar, cloudy, clear, metadata = dataset[index]
#     # output = dataset2[index3]

#     # Convert tensors to numpy arrays
#     sar = sar.squeeze().cpu().numpy()  # Remove channel dimension for SAR
#     cloudy = cloudy.permute(1, 2, 0).cpu().numpy()  # Change from (C, H, W) to (H, W, C)
#     clear = clear.permute(1, 2, 0).cpu().numpy()

#     # output = output.permute(1,2,0).cpu().numpy()


#     mixed = cloudy + clear

#     # Load external .tif image
#     # extra_image = imread(index2)

#     # # If it's grayscale, expand to 3 channels for display
#     # if extra_image.ndim == 2:
#     #     extra_image = np.stack([extra_image]*3, axis=-1)

#     # # Normalize if needed (some TIFFs are in 16-bit)
#     # if extra_image.dtype != np.uint8:
#     #     extra_image = (extra_image / extra_image.max()) * 255
#     #     extra_image = extra_image.astype(np.uint8)

#     # # Plot the images
#     # fig, axes = plt.subplots(1, 4, figsize=(20, 5))

#     # axes[0].imshow(sar, cmap="gray")
#     # axes[0].set_title("SAR Image")

#     # axes[1].imshow(cloudy)
#     # axes[1].set_title("Cloudy Optical (RGB)")

#     # axes[2].imshow(clear)
#     # axes[2].set_title("Clear Optical (RGB)")

#     # axes[3].imshow(extra_image)
#     # axes[3].set_title("Output")
#     # Plot the images
#     fig, axes = plt.subplots(1, 3, figsize=(15, 5))
#     axes[0].imshow(sar)
#     axes[0].imshow(sar, cmap="gray")


#     axes[1].imshow(cloudy)
#     axes[1].set_title("Cloudy Optical (RGB)")

#     axes[2].imshow(clear)
#     axes[2].set_title("Clear Optical (RGB)")

#     for ax in axes:
#         ax.axis("off")

#     plt.show()

#     print("Metadata:", metadata)
# else:
#     print(f"Scene {scene_id}, Patch {patch_id} not found in the dataset.")

