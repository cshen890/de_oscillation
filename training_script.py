"""
training_script.py  —  v2: z-score 归一化 + 22输入/6输出
=========================================================

改动说明:
  1. 训练前先计算 normalization stats (mean/std per channel)
  2. 数据集归一化后输入模型
  3. 模型输入 22ch, 输出 6ch (Ua, Ia, Ub, Ib, Uc, Ic)
  4. loss 只在 6 个输出 channel 上计算
  5. norm_stats 保存在 checkpoint 中, 推理时反归一化还原真实值
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import json
from datetime import datetime

from timeseries_denoising import (
    create_dataloaders,
    create_denoising_model,
    compute_normalization_stats,
    DEFAULT_FEATURES,
    TARGET_FEATURES,
)


class TrainingConfig:
    # Dataset
    WINDOW_SIZE_SECONDS = 2.0
    OVERLAP_RATIO = 0.5
    BATCH_SIZE = 16

    # Training
    LEARNING_RATE = 1e-3
    NUM_EPOCHS = 25
    WEIGHT_DECAY = 1e-5
    OPTIMIZER = "adam"

    # Model
    MODEL_SIZE = "default"
    DROPOUT = 0.1
    USE_SKIP_CONNECTIONS = False

    # ── v2 新增 ──
    INPUT_FEATURES = DEFAULT_FEATURES      # 22 个输入
    TARGET_FEATURES = TARGET_FEATURES      # 6 个输出
    OUTPUT_CHANNELS = 6                    # 模型输出通道数

    # Loss
    LOSS_FUNCTION = "mse"

    # Scheduler
    USE_SCHEDULER = True
    SCHEDULER_TYPE = "reduce_on_plateau"
    SCHEDULER_PATIENCE = 5
    SCHEDULER_FACTOR = 0.5

    # Early stopping
    EARLY_STOPPING_PATIENCE = 10

    # Data paths
    DATA_DIR = "parquet_data/"
    CASES_CSV_PATH = "data/cases.csv"

    # Hardware
    NUM_WORKERS = 4
    PIN_MEMORY = True

    # Logging
    SAVE_CHECKPOINTS = True
    CHECKPOINT_FREQ = 5
    LOG_FREQ = 10
    SAVE_BEST_MODEL = True

    # Output
    OUTPUT_DIR = "training_output"
    CHECKPOINT_DIR = "checkpoints"
    LOGS_DIR = "logs"
    PLOTS_DIR = "plots"


# ═══════════════════════════════════════════════════════════════════════════════
#  工具函数
# ═══════════════════════════════════════════════════════════════════════════════

def create_loss_function(loss_type="mse"):
    if loss_type.lower() == "mse":
        return nn.MSELoss()
    elif loss_type.lower() == "mae":
        return nn.L1Loss()
    elif loss_type.lower() == "smooth_l1":
        return nn.SmoothL1Loss()
    else:
        raise ValueError(f"Unsupported: {loss_type}")


def create_optimizer(model, config):
    if config.OPTIMIZER.lower() == "adam":
        return optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    elif config.OPTIMIZER.lower() == "adamw":
        return optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    elif config.OPTIMIZER.lower() == "sgd":
        return optim.SGD(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY, momentum=0.9)
    else:
        raise ValueError(f"Unsupported: {config.OPTIMIZER}")


def create_scheduler(optimizer, config):
    if not config.USE_SCHEDULER:
        return None
    if config.SCHEDULER_TYPE == "reduce_on_plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=config.SCHEDULER_FACTOR,
            patience=config.SCHEDULER_PATIENCE, verbose=True)
    elif config.SCHEDULER_TYPE == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)
    return None


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
        if self.counter >= self.patience:
            if self.restore_best_weights and self.best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False

    def save_checkpoint(self, model):
        self.best_weights = {k: v.clone() for k, v in model.state_dict().items()}


# ═══════════════════════════════════════════════════════════════════════════════
#  训练 & 验证
# ═══════════════════════════════════════════════════════════════════════════════

def train_epoch(model, train_loader, optimizer, criterion, device, epoch, config, writer=None):
    model.train()
    total_loss = 0
    num_batches = len(train_loader)

    for batch_idx, (noisy, clean) in enumerate(train_loader):
        # noisy: (B, 22, T), clean: (B, 6, T)
        noisy, clean = noisy.to(device), clean.to(device)

        optimizer.zero_grad()
        denoised = model(noisy)  # (B, 6, T)
        loss = criterion(denoised, clean)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % config.LOG_FREQ == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch}, Batch {batch_idx}/{num_batches}, Loss: {loss.item():.6f}, LR: {lr:.2e}")
            if writer:
                step = epoch * num_batches + batch_idx
                writer.add_scalar("Train/BatchLoss", loss.item(), step)
                writer.add_scalar("Train/LR", lr, step)

    return total_loss / num_batches


def validate_epoch(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    num_samples = 0
    with torch.no_grad():
        for noisy, clean in val_loader:
            noisy, clean = noisy.to(device), clean.to(device)
            denoised = model(noisy)
            loss = criterion(denoised, clean)
            total_loss += loss.item() * noisy.size(0)
            num_samples += noisy.size(0)
    return total_loss / num_samples


# ═══════════════════════════════════════════════════════════════════════════════
#  保存 & 绘图
# ═══════════════════════════════════════════════════════════════════════════════

def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, config,
                    norm_stats=None, is_best=False):
    ckpt_dir = Path(config.OUTPUT_DIR) / config.CHECKPOINT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "norm_stats": norm_stats,  # 保存归一化参数, 推理时需要
        "input_features": config.INPUT_FEATURES,
        "target_features": config.TARGET_FEATURES,
        "config": {k: v for k, v in config.__dict__.items() if not k.startswith("_")},
    }
    torch.save(ckpt, ckpt_dir / f"checkpoint_epoch_{epoch}.pth")
    if is_best:
        torch.save(ckpt, ckpt_dir / "best_model.pth")
        print(f"  Saved best model with validation loss: {val_loss:.6f}")


def plot_training_history(train_losses, val_losses, config):
    plots_dir = Path(config.OUTPUT_DIR) / config.PLOTS_DIR
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train"); plt.plot(val_losses, label="Val")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.semilogy(train_losses, label="Train"); plt.semilogy(val_losses, label="Val")
    plt.xlabel("Epoch"); plt.ylabel("Loss (log)"); plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.savefig(plots_dir / "training_history.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_config(config, output_dir):
    d = {k: v for k, v in config.__dict__.items() if not k.startswith("_")}
    with open(Path(output_dir) / "training_config.json", "w") as f:
        json.dump(d, f, indent=2, default=str)


# ═══════════════════════════════════════════════════════════════════════════════
#  主函数
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    config = TrainingConfig()

    output_dir = Path(config.OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)
    (output_dir / config.CHECKPOINT_DIR).mkdir(exist_ok=True)
    (output_dir / config.LOGS_DIR).mkdir(exist_ok=True)
    (output_dir / config.PLOTS_DIR).mkdir(exist_ok=True)
    save_config(config, output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Step 1: 计算归一化参数 ──
    norm_stats_path = output_dir / "norm_stats.json"
    if norm_stats_path.exists():
        print(f"Loading existing norm_stats from {norm_stats_path}")
        with open(norm_stats_path) as f:
            norm_stats = json.load(f)
    else:
        print("Computing normalization stats from clean files...")
        norm_stats = compute_normalization_stats(
            data_dir=config.DATA_DIR,
            cases_csv_path=config.CASES_CSV_PATH,
            features=config.INPUT_FEATURES,
            save_path=str(norm_stats_path),
        )

    # ── Step 2: 创建数据集 (带归一化, 6ch target) ──
    print("\nCreating dataset and dataloaders...")
    dataset_config = {
        "data_dir": config.DATA_DIR,
        "cases_csv_path": config.CASES_CSV_PATH,
        "window_size_seconds": config.WINDOW_SIZE_SECONDS,
        "sampling_rate": 10000,
        "discard_start_seconds": 0.5,
        "noise_start_seconds": 0.9,
        "noise_end_seconds": 10.0,
        "overlap_ratio": config.OVERLAP_RATIO,
        "features": config.INPUT_FEATURES,
        "target_features": config.TARGET_FEATURES,
        "norm_stats": norm_stats,
        "verbose": True,
    }

    train_loader, val_loader, test_loader, full_dataset = create_dataloaders(
        dataset_kwargs=dataset_config,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
    )

    # ── Step 3: 创建模型 (22 输入, 6 输出) ──
    num_input = len(config.INPUT_FEATURES)
    num_output = config.OUTPUT_CHANNELS
    print(f"Creating model: {num_input} input → {num_output} output channels")

    model = create_denoising_model(
        model_size=config.MODEL_SIZE,
        input_channels=num_input,
        output_channels=num_output,
        use_skip_connections=config.USE_SKIP_CONNECTIONS,
        dropout=config.DROPOUT,
    )
    model = model.to(device)

    if hasattr(model, "get_model_info"):
        info = model.get_model_info()
        print(f"  Parameters: {info['total_parameters']:,}")
        print(f"  Input: {info['input_channels']}ch → Output: {info['output_channels']}ch")

    # ── Step 4: 训练 ──
    criterion = create_loss_function(config.LOSS_FUNCTION)
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    early_stopping = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE, restore_best_weights=True)

    log_dir = output_dir / config.LOGS_DIR / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(log_dir)

    print(f"\nStarting training...")
    print(f"  Epochs: {config.NUM_EPOCHS}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    print(f"  Learning rate: {config.LEARNING_RATE}")
    print(f"  Input: {num_input}ch → Output: {num_output}ch")
    print(f"  Normalization: z-score")
    print("-" * 60)

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    start_time = time.time()

    for epoch in range(1, config.NUM_EPOCHS + 1):
        epoch_start = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, epoch, config, writer)
        val_loss = validate_epoch(model, val_loader, criterion, device)

        if scheduler:
            if config.SCHEDULER_TYPE == "reduce_on_plateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        writer.add_scalar("Train/EpochLoss", train_loss, epoch)
        writer.add_scalar("Validation/Loss", val_loss, epoch)

        print(f"Epoch {epoch:2d}/{config.NUM_EPOCHS} | "
              f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
              f"Time: {time.time()-epoch_start:.1f}s"
              f"{' ★ Best' if is_best else ''}")

        if config.SAVE_CHECKPOINTS and epoch % config.CHECKPOINT_FREQ == 0:
            save_checkpoint(model, optimizer, epoch, train_loss, val_loss, config, norm_stats)
        if is_best and config.SAVE_BEST_MODEL:
            save_checkpoint(model, optimizer, epoch, train_loss, val_loss, config, norm_stats, is_best=True)

        if early_stopping(val_loss, model):
            print(f"Early stopping after {epoch} epochs")
            break

    total_time = time.time() - start_time
    print("-" * 60)
    print(f"Training completed! Time: {total_time:.1f}s")
    print(f"  Best val loss: {best_val_loss:.6f}")

    print("\nTesting...")
    test_loss = validate_epoch(model, test_loader, criterion, device)
    print(f"  Test loss: {test_loss:.6f}")

    plot_training_history(train_losses, val_losses, config)

    torch.save({
        "model_state_dict": model.state_dict(),
        "norm_stats": norm_stats,
        "input_features": config.INPUT_FEATURES,
        "target_features": config.TARGET_FEATURES,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val_loss,
        "test_loss": test_loss,
    }, output_dir / "final_model.pth")

    writer.close()
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
