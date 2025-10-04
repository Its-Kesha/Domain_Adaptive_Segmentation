"""
Simple pseudo-label domain adaptation:
1) load source model
2) run inference on target unlabeled images
3) accept high-confidence predictions as pseudo-labels
4) fine-tune on pseudo-labeled target data
This is a simple self-training baseline — effective as a demo in a portfolio.
"""
import argparse
import os
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision.transforms import functional as TF
from domain_adaptive_seg.models.unet import UNet
from domain_adaptive_seg.dataset import SegmentationDataset, generate_image_and_mask
from domain_adaptive_seg.utils import save_checkpoint

class InMemoryPseudoDataset(Dataset):
    def __init__(self, images, masks):
        self.images = images
        self.masks = masks
    def __len__(self): return len(self.images)
    def __getitem__(self, idx):
        return self.images[idx], self.masks[idx]

def generate_pseudo_labels(model, unlabeled_dir, device, threshold=0.9):
    model.eval()
    images = []
    masks = []
    image_files = sorted([f for f in os.listdir(os.path.join(unlabeled_dir,'images')) if f.endswith('.png')])
    for fn in image_files:
        img = Image.open(os.path.join(unlabeled_dir,'images',fn)).convert('RGB')
        t = TF.to_tensor(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(t)
            probs = torch.sigmoid(logits)[0,0]
            mask_np = (probs.cpu().numpy() > 0.5).astype('uint8')
            # Calculate confidence: mean probability on predicted mask
            if mask_np.sum() == 0:
                continue
            conf = probs.cpu().numpy()[mask_np==1].mean()
            if conf >= threshold:
                images.append(t.squeeze(0).cpu())
                masks.append(torch.from_numpy(mask_np).long())
    print(f"Generated {len(images)} pseudo-labels (threshold {threshold})")
    return images, masks

def fine_tune_on_pseudo(model, images, masks, device, epochs=3):
    model.to(device)
    ds = InMemoryPseudoDataset(images, masks)
    loader = DataLoader(ds, batch_size=2, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit = torch.nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train()
        for imgs, msks in loader:
            imgs = imgs.to(device)
            msks = msks.to(device).unsqueeze(1).float()
            logits = model(imgs)
            loss = crit(logits, msks)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"Fine-tune epoch {ep+1} loss {loss.item():.4f}")

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet(n_channels=3, n_classes=1)
    ckpt = torch.load(args.source_checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    images, masks = generate_pseudo_labels(model, args.target_dir, device, threshold=args.confidence)
    if len(images) == 0:
        print("No pseudo-labels generated, lower threshold or provide more confident predictions.")
        return
    fine_tune_on_pseudo(model, images, masks, device, epochs=args.finetune_epochs)
    save_checkpoint({'model_state': model.state_dict()}, args.out)
    print("Saved adapted model:", args.out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--source_checkpoint', required=True)
    parser.add_argument('--target_dir', required=True, help='target unlabeled folder containing images/')
    parser.add_argument('--confidence', type=float, default=0.95)
    parser.add_argument('--finetune_epochs', type=int, default=3)
    parser.add_argument('--out', default='checkpoints/adapted.pth')
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    main(args)