"""
Toy contrastive pretraining script (SimCLR-like scaffold).
This is a teaching scaffold; replace augmentations with real ones and use
a larger dataset for real pretraining.
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from tqdm import tqdm
import os

class TinyEncoder(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        res = models.resnet18(pretrained=False)
        self.features = nn.Sequential(*list(res.children())[:-1])  # global pool output 512
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, out_dim)
        )
    def forward(self, x):
        h = self.features(x)
        z = self.projector(h)
        return F.normalize(z, dim=1)

def nt_xent(z1, z2, t=0.5):
    z = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.t()) / t
    mask = torch.eye(sim.size(0), device=sim.device).bool()
    sim = sim.masked_fill(mask, -1e9)
    positives = torch.exp((z1 * z2).sum(dim=1) / t)
    loss = -torch.log(positives / torch.exp(sim).sum(dim=1)[:z1.size(0)])
    return loss.mean()

def train(args):
    # toy: we generate random tensors as images — replace with real images
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    enc = TinyEncoder().to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=args.lr)
    for ep in range(args.epochs):
        for _ in range(args.steps_per_epoch):
            x = torch.randn(args.batch_size, 3, 224, 224).to(device)
            x1 = x + 0.01 * torch.randn_like(x)
            x2 = x + 0.01 * torch.randn_like(x)
            z1 = enc(x1)
            z2 = enc(x2)
            loss = nt_xent(z1, z2)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"Epoch {ep+1}, loss {loss.item():.4f}")
    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(enc.state_dict(), os.path.join(args.out_dir, 'tiny_encoder.pth'))
    print("Pretraining done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--steps_per_epoch', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--out_dir', default='checkpoints/pretrain')
    args = parser.parse_args()
    train(args)