"""
Training script for semantic segmentation (UNet). Designed to be readable and research-friendly.
Usage:
    python -m domain_adaptive_seg.train --data_dir data/source --epochs 10 --batch_size 4
"""
import argparse
import os
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from tqdm import tqdm

from domain_adaptive_seg.dataset import SegmentationDataset
from domain_adaptive_seg.models.unet import UNet
from domain_adaptive_seg.utils import dice_coeff, save_checkpoint
from torchvision.transforms import Compose

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_ds = SegmentationDataset(os.path.join(args.data_dir), transforms=None)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = UNet(n_channels=3, n_classes=1)
    model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_dice = 0.0
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device).unsqueeze(1).float()
            outputs = model(images)
            loss = criterion(outputs, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            pbar.set_postfix(loss=running_loss/ (pbar.n+1))
        # simple validation on a small heldout set (reuse some examples)
        model.eval()
        with torch.no_grad():
            imgs, msks = next(iter(loader))
            imgs = imgs.to(device)
            msks = msks.to(device)
            logits = model(imgs)
            preds = torch.sigmoid(logits) > 0.5
            dice = dice_coeff(preds.byte(), msks.byte())
            print(f"Epoch {epoch+1} dice (on sample) = {dice:.4f}")
            if dice > best_dice:
                outp = args.model_out
                save_checkpoint({'epoch': epoch+1, 'model_state': model.state_dict(), 'optimizer': optimizer.state_dict()}, outp)
                best_dice = dice
                print(f"Saved best model to {outp}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True, help='dataset folder containing images/ and masks/')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--model_out', default='checkpoints/unet_best.pth')
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    train(args)