"""
Representation Health + Linear Probing + Cosine k-NN evaluation on CIFAR-10
for pretrained I-JEPA target_encoder.

Metrics reported:
  1. Effective Rank (eRank), dead dims, top-1 variance ratio
  2. Scale-invariant Cosine k-NN Top-1 (k=20, T=0.07)
  3. Raw Linear Probe Top-1 (apples-to-apples vs 52.52% baseline)
  4. Standardized (z-score) Linear Probe Top-1 (removes feature scale confound)

Usage:
    uv run python eval_linear.py --ckpt logs/vits16_rtx5060_jvp_v2/jepa-latest.pth.tar
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader

import src.models.vision_transformer as vit


def load_target_encoder(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["target_encoder"]
    sd = {k.replace("module.", ""): v for k, v in sd.items()}

    encoder = vit.__dict__["vit_small"](img_size=[224], patch_size=16)
    msg = encoder.load_state_dict(sd, strict=False)
    print(f"Loaded target_encoder from {ckpt_path} ({msg})")
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder


@torch.no_grad()
def extract_features(encoder, loader, device):
    feats, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            z = encoder(x)
            z = z.mean(dim=1)
        feats.append(z.float().cpu())
        labels.append(y)
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def compute_repr_health(X_test):
    Zc = X_test - X_test.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Zc)
    p = s / (s.sum() + 1e-12)
    erank = torch.exp(-(p * torch.log(p + 1e-12)).sum()).item()
    top1_var = (s[0].pow(2) / (s.pow(2).sum() + 1e-12)).item()
    per_dim_std = X_test.std(dim=0)
    dead_dims = int((per_dim_std < 1e-3).sum().item())
    return erank, top1_var, dead_dims, per_dim_std.mean().item()


@torch.no_grad()
def eval_cosine_knn(X_train, y_train, X_test, y_test, device, k=20, temp=0.07, num_classes=10):
    Xt = F.normalize(X_train.to(device), p=2, dim=-1)
    yt = y_train.to(device)
    Xq = F.normalize(X_test.to(device), p=2, dim=-1)
    yq = y_test.to(device)

    correct = 0
    bs = 512
    for i in range(0, Xq.size(0), bs):
        q = Xq[i:i + bs]
        sim = q @ Xt.T
        topk_sim, topk_idx = sim.topk(k, dim=-1)
        topk_labels = yt[topk_idx]
        weights = torch.exp(topk_sim / temp)
        probs = torch.zeros(q.size(0), num_classes, device=device)
        probs.scatter_add_(1, topk_labels, weights)
        preds = probs.argmax(dim=1)
        correct += (preds == yq[i:i + bs]).sum().item()
    return 100.0 * correct / Xq.size(0)


def train_linear_probe(X_train, y_train, X_test, y_test, device, epochs=50, lr=1e-2, seed=42, tag="Raw"):
    torch.manual_seed(seed)
    feat_dim = X_train.size(1)
    head = nn.Linear(feat_dim, 10).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    X_train_d, y_train_d = X_train.to(device), y_train.to(device)
    X_test_d, y_test_d = X_test.to(device), y_test.to(device)

    best_acc = 0.0
    bs = 512
    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(X_train_d.size(0), device=device)
        for i in range(0, X_train_d.size(0), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = criterion(head(X_train_d[idx]), y_train_d[idx])
            loss.backward()
            opt.step()
        scheduler.step()

        head.eval()
        with torch.no_grad():
            acc = (head(X_test_d).argmax(dim=1) == y_test_d).float().mean().item() * 100.0
            best_acc = max(best_acc, acc)
        if ep % 10 == 0 or ep == 1:
            print(f"[{tag}] Epoch {ep:2d}/{epochs} | Test Top-1 Acc: {acc:.2f}% (Best: {best_acc:.2f}%)")
    return best_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="path to jepa-latest.pth.tar")
    parser.add_argument("--data-raw", default="./data_raw")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    transform = T.Compose([
        T.Resize(224),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    train_ds = CIFAR10(root=args.data_raw, train=True, download=True, transform=transform)
    test_ds = CIFAR10(root=args.data_raw, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    encoder = load_target_encoder(args.ckpt, args.device)

    print("Extracting train features...")
    X_train, y_train = extract_features(encoder, train_loader, args.device)
    print("Extracting test features...")
    X_test, y_test = extract_features(encoder, test_loader, args.device)

    erank, top1_var, dead_dims, mean_std = compute_repr_health(X_test)
    knn_acc = eval_cosine_knn(X_train, y_train, X_test, y_test, args.device)
    print(f"\n[Repr Health] eRank: {erank:.2f}/384 | Top-1 Var: {top1_var:.3f} | Dead Dims: {dead_dims} | Mean Std: {mean_std:.4f}")
    print(f"[Cosine k-NN] Top-1 Acc (k=20, T=0.07): {knn_acc:.2f}%\n")

    raw_best = train_linear_probe(X_train, y_train, X_test, y_test, args.device, args.epochs, args.lr, args.seed, tag="Raw")

    mean = X_train.mean(dim=0, keepdim=True)
    std = X_train.std(dim=0, keepdim=True).clamp_min(1e-6)
    std_best = train_linear_probe(
        (X_train - mean) / std, y_train, (X_test - mean) / std, y_test,
        args.device, args.epochs, args.lr, args.seed, tag="Z-Score"
    )

    print("\n================ Summary ================")
    print(f"  eRank (max 384)          : {erank:.2f} (dead dims: {dead_dims})")
    print(f"  Cosine k-NN Top-1        : {knn_acc:.2f}%")
    print(f"  Raw Linear Probe Top-1   : {raw_best:.2f}%")
    print(f"  Z-Score Linear Probe     : {std_best:.2f}%")
    print("=========================================")


if __name__ == "__main__":
    main()
