"""
Dataset utilities:
- make_and_save_examples(out_dir, n): generate small synthetic images + masks
- SegmentationDataset: PyTorch Dataset for image-mask pairs
"""

import os
import random
from PIL import Image, ImageDraw
import numpy as np
from torchvision.transforms import functional as TF
from torch.utils.data import Dataset
import torch

def generate_image_and_mask(width=256, height=256, n_shapes=3):
    """Generate synthetic RGB image and binary mask with random shapes."""
    img = Image.new('RGB', (width, height), (255, 255, 255))
    mask = Image.new('L', (width, height), 0)
    draw_img = ImageDraw.Draw(img)
    draw_mask = ImageDraw.Draw(mask)

    for _ in range(n_shapes):
        shape_type = random.choice(['rectangle', 'ellipse', 'triangle'])
        x1 = random.randint(10, width-80)
        y1 = random.randint(10, height-80)
        x2 = random.randint(x1+30, min(width-10, x1+160))
        y2 = random.randint(y1+30, min(height-10, y1+160))
        color = tuple(random.randint(40, 220) for _ in range(3))
        if shape_type == 'rectangle':
            draw_img.rectangle([x1, y1, x2, y2], fill=color)
            draw_mask.rectangle([x1, y1, x2, y2], fill=255)
        elif shape_type == 'ellipse':
            draw_img.ellipse([x1, y1, x2, y2], fill=color)
            draw_mask.ellipse([x1, y1, x2, y2], fill=255)
        else:
            x3 = random.randint(x1, x2)
            y3 = random.randint(y1, y2)
            draw_img.polygon([(x1, y2), (x2, y2), (x3, y1)], fill=color)
            draw_mask.polygon([(x1, y2), (x2, y2), (x3, y1)], fill=255)

    return img, mask

def make_and_save_examples(out_dir='examples', n=50):
    images_dir = os.path.join(out_dir, 'images')
    masks_dir = os.path.join(out_dir, 'masks')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)
    for i in range(n):
        img, mask = generate_image_and_mask()
        img.save(os.path.join(images_dir, f'image_{i:04d}.png'))
        mask.save(os.path.join(masks_dir, f'mask_{i:04d}.png'))
    print(f"Saved {n} examples to {out_dir}")

class SegmentationDataset(Dataset):
    """
    Standard image-mask dataset. Expects:
    root/
      images/
        *.png
      masks/
        *.png
    Returns: image tensor (C,H,W), mask tensor (H,W) with values {0,1}
    """
    def __init__(self, root_dir, transforms=None):
        self.root_dir = root_dir
        self.images_dir = os.path.join(root_dir, 'images')
        self.masks_dir = os.path.join(root_dir, 'masks')
        self.ids = sorted([f for f in os.listdir(self.images_dir) if f.lower().endswith('.png')])
        self.transforms = transforms

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.ids[idx])
        mask_path = os.path.join(self.masks_dir, self.ids[idx].replace('image_', 'mask_'))
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        image = TF.to_tensor(image)   # float tensor 0..1
        mask = torch.from_numpy(np.array(mask) > 127).long()  # H,W (0/1)
        if self.transforms:
            image = self.transforms(image)
        return image, mask