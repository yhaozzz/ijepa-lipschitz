"""
Automatically download CIFAR-10 and export it into ImageFolder format
under ./data/train/<class_name>/*.png for I-JEPA training.
"""

import os
from torchvision.datasets import CIFAR10


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    raw_dir = os.path.join(root, "data_raw")
    out_dir = os.path.join(root, "data", "train")

    print("Downloading CIFAR-10...")
    ds = CIFAR10(root=raw_dir, train=True, download=True)
    classes = ds.classes

    for c in classes:
        os.makedirs(os.path.join(out_dir, c), exist_ok=True)

    print(f"Exporting {len(ds)} images to {out_dir}...")
    for idx, (img, label) in enumerate(ds):
        c_name = classes[label]
        img.save(os.path.join(out_dir, c_name, f"{idx:05d}.png"))
        if (idx + 1) % 10000 == 0:
            print(f"  {idx + 1}/{len(ds)} done")

    print("Done! You can now run:")
    print("  python main.py --fname configs/rtx5060_vits16.yaml --devices cuda:0")


if __name__ == "__main__":
    main()
