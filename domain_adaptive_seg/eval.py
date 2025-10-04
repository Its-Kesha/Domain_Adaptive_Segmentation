"""
Evaluate a segmentation model on a labeled dataset and save visualizations.
Usage:
    python -m domain_adaptive_seg.eval --model_path checkpoints/unet_best.pth --data_dir data/val --out_dir results
"""

import argparse
import os
import torch
from torch.utils.data import DataLoader
from datetime import datetime
import pandas as pd
from tqdm import tqdm

from domain_adaptive_seg.dataset import SegmentationDataset
from domain_adaptive_seg.models.unet import UNet
from domain_adaptive_seg.utils import dice_coeff, iou_score, overlay_masks

def evaluate(model_path, data_dir, out_dir, threshold):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Check folder structure
    images_dir = os.path.join(data_dir, 'images')
    masks_dir = os.path.join(data_dir, 'masks')
    if not os.path.exists(images_dir) or not os.path.exists(masks_dir):
        raise FileNotFoundError(f"Missing 'images/' or 'masks/' inside {data_dir}")

    # Timestamped output folder
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(out_dir, f'eval_{timestamp}')
    os.makedirs(out_dir, exist_ok=True)

    # Load model
    model = UNet(n_channels=3, n_classes=1).to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt['model_state'] if 'model_state' in ckpt else ckpt)

    # Load data
    ds = SegmentationDataset(data_dir)
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    dices = []
    ious = []

    for i, (img, mask) in enumerate(tqdm(loader, desc="Evaluating")):
        img = img.to(device)
        with torch.no_grad():
            logit = model(img)
            pred = (torch.sigmoid(logit) > threshold).squeeze(0).squeeze(0).cpu()

        d = dice_coeff(pred, mask)
        j = iou_score(pred, mask)
        dices.append(d)
        ious.append(j)

        overlay_masks(img.cpu().squeeze(0), pred.numpy().astype('uint8'),
                      out_path=os.path.join(out_dir, f'vis_{i:03d}.png'))

    # Save metrics
    df = pd.DataFrame({'dice': dices, 'iou': ious})
    df.to_csv(os.path.join(out_dir, 'metrics.csv'), index=False)

    print(f"Mean Dice: {sum(dices)/len(dices):.4f}, Mean IoU: {sum(ious)/len(ious):.4f}")
    print(f"Results saved to: {out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--out_dir', default='results')
    parser.add_argument('--threshold', type=float, default=0.5, help='Binarization threshold for prediction')
    args = parser.parse_args()

    evaluate(args.model_path, args.data_dir, args.out_dir, args.threshold)