"""
Utilities: metrics, visualization, transforms
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from torchvision.transforms import functional as TF
from PIL import Image, ImageDraw

def dice_coeff(pred, target, eps=1e-6):
    """Compute Dice for binary segmentation. pred, target are binary masks (0/1)."""
    pred = pred.view(-1).float()
    target = target.view(-1).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    dice = (2.0 * inter + eps) / (union + eps)
    return dice.item()

def iou_score(pred, target, eps=1e-6):
    pred = pred.view(-1).float()
    target = target.view(-1).float()
    inter = (pred * target).sum()
    union = (pred + target - pred*target).sum()
    return ((inter + eps) / (union + eps)).item()

def overlay_masks(image_tensor, mask_numpy, out_path=None):
    """Overlay binary mask onto image tensor (C,H,W) and save."""
    img = (image_tensor.permute(1,2,0).cpu().numpy() * 255).astype('uint8')
    pil = Image.fromarray(img)
    mask_img = Image.fromarray((mask_numpy * 120).astype('uint8'), mode='L')
    colored = Image.new('RGBA', pil.size, (255,0,0,100))
    pil.paste(colored, (0,0), mask_img)
    if out_path:
        pil.save(out_path)
    return pil

def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)