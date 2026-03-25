"""
plot_history.py  —  从 checkpoint 读取训练历史并画图

用法:
    python plot_history.py
    python plot_history.py --checkpoint training_output/checkpoints/best_model.pth
    python plot_history.py --checkpoint training_output/final_model.pth
"""

import argparse
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import glob
import re


def find_best_checkpoint(output_dir="training_output"):
    """按优先级找 checkpoint: final_model > best_model > 最新 epoch"""
    base = Path(output_dir)

    # 优先 final_model (包含完整历史)
    if (base / "final_model.pth").exists():
        return str(base / "final_model.pth")

    ckpt_dir = base / "checkpoints"
    if (ckpt_dir / "best_model.pth").exists():
        return str(ckpt_dir / "best_model.pth")

    files = glob.glob(str(ckpt_dir / "checkpoint_epoch_*.pth"))
    if files:
        files.sort(key=lambda f: int(re.search(r"epoch_(\d+)", f).group(1))
                   if re.search(r"epoch_(\d+)", f) else 0)
        return files[-1]

    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output_dir", default="training_output")
    args = parser.parse_args()

    ckpt_path = args.checkpoint or find_best_checkpoint(args.output_dir)
    if not ckpt_path:
        print("未找到 checkpoint!"); return

    print(f"Loading: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    train_losses = ckpt.get("train_losses", [])
    val_losses = ckpt.get("val_losses", [])
    best_val = ckpt.get("best_val_loss", None)
    test_loss = ckpt.get("test_loss", None)
    epoch = ckpt.get("epoch", len(train_losses))

    if not train_losses:
        print("Checkpoint 中没有 train_losses 历史!")
        print(f"  只有: epoch={epoch}, train_loss={ckpt.get('train_loss','?')}, val_loss={ckpt.get('val_loss','?')}")
        return

    print(f"  Epochs: {len(train_losses)}")
    print(f"  Final train loss: {train_losses[-1]:.6f}")
    print(f"  Final val loss:   {val_losses[-1]:.6f}")
    if best_val is not None:
        print(f"  Best val loss:    {best_val:.6f}")
    if test_loss is not None:
        print(f"  Test loss:        {test_loss:.6f}")

    epochs = range(1, len(train_losses) + 1)

    # ── 画图 ──
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    # 1. 线性尺度
    ax = axes[0]
    ax.plot(epochs, train_losses, 'b-o', markersize=3, linewidth=1.5, label='Training Loss')
    ax.plot(epochs, val_losses, 'r-o', markersize=3, linewidth=1.5, label='Validation Loss')
    if best_val is not None:
        best_epoch = val_losses.index(min(val_losses)) + 1
        ax.axvline(x=best_epoch, color='green', linestyle='--', alpha=0.5, label=f'Best @ epoch {best_epoch}')
        ax.scatter([best_epoch], [min(val_losses)], color='green', s=100, zorder=5, marker='*')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training & Validation Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Log 尺度
    ax = axes[1]
    ax.semilogy(epochs, train_losses, 'b-o', markersize=3, linewidth=1.5, label='Training Loss')
    ax.semilogy(epochs, val_losses, 'r-o', markersize=3, linewidth=1.5, label='Validation Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (log)')
    ax.set_title('Loss (Log Scale)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Train-Val gap
    ax = axes[2]
    gap = [t - v for t, v in zip(train_losses, val_losses)]
    colors = ['tab:red' if g > 0 else 'tab:blue' for g in gap]
    ax.bar(epochs, gap, color=colors, alpha=0.7)
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Train Loss - Val Loss')
    ax.set_title('Overfitting Gap (red=train>val)')
    ax.grid(True, alpha=0.3)

    fig.suptitle(f"Training History ({len(train_losses)} epochs)", fontsize=14, y=1.02)
    fig.tight_layout()

    save_path = Path(args.output_dir) / "plots" / "training_history_detailed.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nSaved: {save_path}")

    # ── 打印表格 ──
    print(f"\n{'Epoch':>6s} {'Train':>12s} {'Val':>12s} {'Gap':>12s}")
    print("-" * 44)
    for i, (tl, vl) in enumerate(zip(train_losses, val_losses)):
        marker = " ★" if vl == min(val_losses) else ""
        print(f"{i+1:>6d} {tl:>12.4f} {vl:>12.4f} {tl-vl:>12.4f}{marker}")


if __name__ == "__main__":
    main()
