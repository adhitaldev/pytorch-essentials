"""
Defines a generic dataset that applies to key point detection
"""
import os
import ast
import json
import torch
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms.v2 import functional as F
from torchvision import tv_tensors, transforms

img_extensions =('.jpg', 'jpeg', '.png', 'jpeg')
anno_extensions = '.json'
IN_H, IN_W = 256, 192 # Standard HRnet input dimension

class HRnetKeypointDetectionDataset(Dataset):
    """
    Generic dataset class for HRNet keypoint detection tasks. Takes in an image
    and keypoint annotations including class_label, keypoints labels, 
    transformations and then creates a dataset out of it.

    NOTE:
    This is a dataset for top-down pipeline i.e it assumes that there is a single object
    per image with keypoints. If the original image had multiple classes, they need to be
    cropped to single images and passed to this dataset class.

    Args:
    images_dir: folder with images
    annotations_dict: Dictionary that already has the mapping of image to class and keypoints. 
                      Each image_key needs to have these value items:  
                        a) 'keypoints' which is a list of single flatteened list keypoints in this order:
                                (x0, y0, visibility0,x1, y1, visibility1, ...)
                        b) 'class_id' the idx for the class of the bounding box that provides the keypoints
    transforms: optional
    idx_to_class:  Idx  to class names (example: {0: 'dog'})
    idx_to_keypts: Idx to keypoint names (example: {0: 'nose'}), 
    input_size: expected input for HRnet (default is 256 x 192)
    sigma: Gaussian radius for groudth truth heatmap generation
    """
    def __init__(self, 
                images_dir, 
                annotations_dict,
                mean=None,
                std=None,
                transform=None,
                idx_to_class=None,
                idx_to_keypts=None, 
                input_size=(IN_H, IN_W),
                flip_pairs=None,
                sigma=2,
                is_train=True):

        self.images_dir = images_dir
        self.annotations_dict = annotations_dict
        self.mean = mean
        self.std = std
        self.idx_to_class = idx_to_class
        self.idx_to_keypts = idx_to_keypts
        self.num_keypts = len(self.idx_to_keypts) # This is the total number of keypoints to learn about
        self.target_height, self.target_width = input_size
        self.flip_pairs = flip_pairs
        self.sigma = sigma
        self.is_train = is_train

        # HRnet stage 4 output spatial size is downsampled by a factor of 4
        self.downsample_factor = 4
        self.heatmap_height = self.target_height // self.downsample_factor
        self.heatmap_width = self.target_width // self.downsample_factor

        # Transforms
        if transform:
            self.transform = transform
        else:
            self.transform = V2T.Compose([
                V2T.ToDtype(torch.float32, scale=True),
                V2T.Normalize(mean=self.mean, std=self.std)
            ])

        print(f"\n--- Creating {HRnetKeypointDetectionDataset.__name__} ---")
        print(f"Image dir: {self.images_dir}")
        print(f"Length annotation dict: {len(self.annotations_dict)}")
        print(f"Mean: {self.mean} Std: {self.std}")
        print(f"Transforms: {self.transform}")
        print(f"Class labels: {self.idx_to_class}")
        print(f"Keypoint labels: {self.idx_to_keypts}")
        print(f"Total keypoints: {self.num_keypts}")
        print(f"Target Height: {self.target_height} Target Width: {self.target_width}")
        print(f"Heatmap Sigma: {self.sigma} Height: {self.heatmap_height} Width: {self.heatmap_width}")
        print(f"Is training: {self.is_train}")

        # sort out the files
        self.images = set()
        self.annotations = set()
        for file in os.listdir(self.images_dir):
            if file.lower().endswith(img_extensions):
                self.images.add(file)

        print(f"Total Images: {len(self.images)}")
        print(f"Total Annotations: {len(self.annotations_dict)}")
      
        self.images = sorted(list(self.images))

    def __len__(self):
        return len(self.images)

    def _generate_heatmaps(self, scaled_keypoints):
        """
        Renders unbiased sub-pixel 2D Gaussians for N keypoints.
        Returns:
            heatmaps: (N, heatmap_height, heatmap_width) float32 tensor
            mask:     (N, 1) float32 tensor (1.0 = valid, 0.0 = ignore)
        """
        heatmaps = np.zeros(
            (self.num_keypts, self.heatmap_height, self.heatmap_width), dtype=np.float32
        )
        mask = np.zeros((self.num_keypts, 1), dtype=np.float32)

        tmp_size = int(np.ceil(self.sigma * 3))

        for k_idx, (x, y, vis) in enumerate(scaled_keypoints):
            if vis == 0 or x < 0 or y < 0:
                continue

            hm_x = x / self.downsample_factor
            hm_y = y / self.downsample_factor

            # Integer center for bounding patch window
            mu_x = int(round(hm_x))
            mu_y = int(round(hm_y))

            ul_x, ul_y = mu_x - tmp_size, mu_y - tmp_size
            br_x, br_y = mu_x + tmp_size + 1, mu_y + tmp_size + 1

            # Skip if completely outside heatmap bounds
            if (
                ul_x >= self.heatmap_width
                or ul_y >= self.heatmap_height
                or br_x <= 0
                or br_y <= 0
            ):
                continue

            # Build coordinate grid directly in heatmap space so peak sits at exact float (hm_x, hm_y)
            xs = np.arange(ul_x, br_x, dtype=np.float32)
            ys = np.arange(ul_y, br_y, dtype=np.float32)[:, np.newaxis]
            gaussian = np.exp(-((xs - hm_x) ** 2 + (ys - hm_y) ** 2) / (2 * self.sigma ** 2))

            # Valid intersection slices
            g_x0, g_x1 = max(0, -ul_x), min(br_x, self.heatmap_width) - ul_x
            g_y0, g_y1 = max(0, -ul_y), min(br_y, self.heatmap_height) - ul_y
            img_x0, img_x1 = max(0, ul_x), min(br_x, self.heatmap_width)
            img_y0, img_y1 = max(0, ul_y), min(br_y, self.heatmap_height)

            if g_x1 > g_x0 and g_y1 > g_y0:
                heatmaps[k_idx, img_y0:img_y1, img_x0:img_x1] = np.maximum(
                    heatmaps[k_idx, img_y0:img_y1, img_x0:img_x1],
                    gaussian[g_y0:g_y1, g_x0:g_x1],
                )
                mask[k_idx] = 1.0

        return torch.from_numpy(heatmaps), torch.from_numpy(mask)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        item = self.annotations_dict[img_name]

        # 1. Read and resize image
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        orig_w, orig_h = image.size
        image_resized = image.resize(
            (self.target_width, self.target_height), Image.BILINEAR
        )


        # 2. Rescale pixel keypoints from original image size to target size 
        scale_x = self.target_width / orig_w
        scale_y = self.target_height / orig_h

        raw_kpts = item["keypoints"]
        coords = []
        visibilities = []

        for k_idx in range(self.num_keypts):
            x_norm = raw_kpts[k_idx * 3]
            y_norm = raw_kpts[k_idx * 3 + 1]
            viz = raw_kpts[k_idx * 3 + 2]
            if viz > 0:
                x_pixel = x_norm * scale_x
                y_pixel = y_norm * scale_y
            else:
                x_pixel, y_pixel = 0.0, 0.0

            coords.append([x_pixel, y_pixel])
            visibilities.append(viz)

        # ------------------ HORIZONTAL FLIP (WITH INDEX SWAPPING) ------------------
        if self.is_train  and self.flip_pairs and random.random() < 0.5:
            # A. Mirror the PIL image horizontally
            image_resized = ImageOps.mirror(image_resized)

            # B. Mirror the x-coordinates for visible keypoints
            for k_idx in range(self.num_keypts):
                if visibilities[k_idx] > 0:
                    coords[k_idx][0] = (self.target_width - 1.0) - coords[k_idx][0]

            # C. Swap Left/Right symmetric keypoint pairs (both coords and visibility)
            for left_idx, right_idx in self.flip_pairs:
                coords[left_idx], coords[right_idx] = (
                    coords[right_idx],
                    coords[left_idx],
                )
                visibilities[left_idx], visibilities[right_idx] = (
                    visibilities[right_idx],
                    visibilities[left_idx],
                )

        # 3. Apply joint geometric & photometric transforms
        if self.transform is not None:
            # Wrap image and keypoints into tv_tensors so v2 transforms update both simultaneously
            # Note: canvas_size in tv_tensors expects (height, width)
            img_tv = tv_tensors.Image(F.pil_to_tensor(image_resized))
            kpts_tv = tv_tensors.KeyPoints(
                torch.tensor(coords, dtype=torch.float32),
                canvas_size=(self.target_height, self.target_width),
            )

            image_tensor, kpts_tv = self.transform(img_tv, kpts_tv)
            aug_coords = kpts_tv.tolist()
        else:
            image_tensor = F.to_dtype(
                F.pil_to_tensor(image_resized), torch.float32, scale=True
            )
            aug_coords = coords

        # 4. Reconstruct scaled_kpts and invalidate keypoints pushed out of bounds
        scaled_kpts = []
        for k_idx in range(self.num_keypts):
            x_aug, y_aug = aug_coords[k_idx]
            viz = visibilities[k_idx]

            # If rotation/zoom pushed a visible keypoint outside the image canvas, set viz = 0
            if viz > 0 and (
                x_aug < 0
                or x_aug >= self.target_width
                or y_aug < 0
                or y_aug >= self.target_height
            ):
                viz = 0
                x_aug, y_aug = 0.0, 0.0

            scaled_kpts.append([x_aug, y_aug, viz])

        # 5. Generate the heatmaps and visibility mask
        target_heatmaps, target_mask = self._generate_heatmaps(scaled_kpts)

        # 6. Extract class idx
        class_idx = item["class_id"]
        class_id = torch.tensor(class_idx, dtype=torch.long)
        return image_tensor, target_heatmaps, target_mask, class_id

