"""
resume_training.py  —  v2: 从 checkpoint 恢复训练
===================================================
与 training_script.py v2 配置完全一致 (z-score + 22in/6out)
额外增加: IO 重试, OOM 跳过, 每 epoch 保存 checkpoint

用法:
    python resume_training.py
    python resume_training.py --checkpoint training_output/checkpoints/best_model.pth
    python resume_training.py --epochs 50
"""

import argparse
import os
import time
import glob
import re
import gc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import json
from datetime import datetime

from timeseries_denoising import (
    TimeseriesDenoisingDataset,
    create_dataloaders,
    create_denoising_model,
    DEFAULT_FEATURES,
    TARGET_FEATURES,
)


class TrainingConfig:
    WINDOW_SIZE_SECONDS = 2.0
    OVERLAP_RATIO = 0.5
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-3
    NUM_EPOCHS = 25
    WEIGHT_DECAY = 1e-5
    OPTIMIZER = "adam"
    MODEL_SIZE = "default"
    DROPOUT = 0.1
    USE_SKIP_CONNECTIONS = False
    INPUT_FEATURES = DEFAULT_FEATURES
    TARGET_FEATURES = TARGET_FEATURES
    OUTPUT_CHANNELS = 6
    LOSS_FUNCTION = "mse"
    USE_SCHEDULER = True
    SCHEDULER_TYPE = "reduce_on_plateau"
    SCHEDULER_PATIENCE = 5
    SCHEDULER_FACTOR = 0.5
    EARLY_STOPPING_PATIENCE = 10
    DATA_DIR = "parquet_data/"
    CASES_CSV_PATH = "data/cases.csv"
    NUM_WORKERS = 4
    PIN_MEMORY = True
    SAVE_CHECKPOINTS = True
    CHECKPOINT_FREQ = 5
    LOG_FREQ = 10
    SAVE_BEST_MODEL = True
    OUTPUT_DIR = "training_output"
    CHECKPOINT_DIR = "checkpoints"
    LOGS_DIR = "logs"
    PLOTS_DIR = "plots"


class RobustCachedDataset(TimeseriesDenoisingDataset):
    """IO 重试 + 缓存"""
    def __init__(self, *args, cache_size=1024, max_retries=5, retry_delay=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self._cache, self._cache_size = {}, cache_size
        self._max_retries, self._retry_delay = max_retries, retry_delay

    def _load_file_data(self, file_id):
        if file_id in self._cache:
            return self._cache[file_id]
        import time as _t
        for attempt in range(self._max_retries):
            try:
                data = super()._load_file_data(file_id)
                if len(self._cache) >= self._cache_size:
                    for k in list(self._cache.keys())[:len(self._cache)//2]:
                        del self._cache[k]
                self._cache[file_id] = data
                return data
            except OSError as e:
                if attempt < self._max_retries - 1:
                    w = self._retry_delay * (2 ** attempt)
                    print(f"  [IO] {file_id}: {e}, retry in {w:.0f}s ({attempt+1}/{self._max_retries})")
                    _t.sleep(w)
                else: raise


def create_robust_dataloaders(config, norm_stats):
    ds_cfg = {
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
    full_ds = RobustCachedDataset(**ds_cfg)
    total = len(full_ds)
    tr = int(0.8*total); va = int(0.1*total); te = total-tr-va
    torch.manual_seed(42)
    tr_ds, va_ds, te_ds = torch.utils.data.random_split(full_ds, [tr, va, te])
    kw = {"num_workers": config.NUM_WORKERS, "pin_memory": config.PIN_MEMORY}
    return (
        torch.utils.data.DataLoader(tr_ds, batch_size=config.BATCH_SIZE, shuffle=True, **kw),
        torch.utils.data.DataLoader(va_ds, batch_size=config.BATCH_SIZE, shuffle=False, **kw),
        torch.utils.data.DataLoader(te_ds, batch_size=config.BATCH_SIZE, shuffle=False, **kw),
        full_ds,
    )


def create_loss_function(t="mse"):
    return {"mse": nn.MSELoss(), "mae": nn.L1Loss(), "smooth_l1": nn.SmoothL1Loss()}[t.lower()]

def create_optimizer(model, cfg):
    if cfg.OPTIMIZER.lower() == "adam":
        return optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    elif cfg.OPTIMIZER.lower() == "adamw":
        return optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    return optim.SGD(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY, momentum=0.9)

def create_scheduler(opt, cfg):
    if not cfg.USE_SCHEDULER: return None
    if cfg.SCHEDULER_TYPE == "reduce_on_plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=cfg.SCHEDULER_FACTOR, patience=cfg.SCHEDULER_PATIENCE, verbose=True)
    elif cfg.SCHEDULER_TYPE == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.NUM_EPOCHS)
    return None


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0, restore_best_weights=True):
        self.patience, self.min_delta = patience, min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss, self.counter, self.best_weights = None, 0, None
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss; self._save(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss; self.counter = 0; self._save(model)
        else: self.counter += 1
        if self.counter >= self.patience:
            if self.restore_best_weights and self.best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False
    def _save(self, model):
        self.best_weights = {k: v.clone() for k, v in model.state_dict().items()}


def train_epoch(model, loader, optimizer, criterion, device, epoch, config, writer=None):
    model.train()
    total_loss, ok = 0, 0
    n = len(loader)
    for bi, (noisy, clean) in enumerate(loader):
        try:
            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad()
            loss = criterion(model(noisy), clean)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item(); ok += 1
            if bi % config.LOG_FREQ == 0:
                print(f"Epoch {epoch}, Batch {bi}/{n}, Loss: {loss.item():.6f}, LR: {optimizer.param_groups[0]['lr']:.2e}")
                if writer: writer.add_scalar("Train/BatchLoss", loss.item(), epoch*n+bi)
            del noisy, clean, loss
        except OSError as e:
            print(f"  [IO] batch {bi}: {e}"); continue
        except torch.cuda.OutOfMemoryError:
            print(f"  [OOM] batch {bi}"); torch.cuda.empty_cache(); gc.collect(); optimizer.zero_grad(); continue
    return total_loss / max(ok, 1)

def validate_epoch(model, loader, criterion, device):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for noisy, clean in loader:
            try:
                noisy, clean = noisy.to(device), clean.to(device)
                total += criterion(model(noisy), clean).item() * noisy.size(0)
                n += noisy.size(0)
            except (OSError, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache(); continue
    return total / max(n, 1)


def save_checkpoint(model, optimizer, epoch, tl, vl, config, norm_stats=None,
                    scheduler=None, train_losses=None, val_losses=None,
                    best_val_loss=None, is_best=False):
    d = Path(config.OUTPUT_DIR) / config.CHECKPOINT_DIR
    d.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "epoch": epoch, "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": tl, "val_loss": vl,
        "train_losses": train_losses or [], "val_losses": val_losses or [],
        "best_val_loss": best_val_loss, "norm_stats": norm_stats,
        "input_features": config.INPUT_FEATURES, "target_features": config.TARGET_FEATURES,
    }
    if scheduler: ckpt["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(ckpt, d / f"checkpoint_epoch_{epoch}.pth")
    if is_best:
        torch.save(ckpt, d / "best_model.pth")
        print(f"  Saved best model (val_loss: {vl:.6f})")

def plot_training_history(tl, vl, config):
    d = Path(config.OUTPUT_DIR) / config.PLOTS_DIR; d.mkdir(parents=True, exist_ok=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(tl, label="Train"); a1.plot(vl, label="Val"); a1.legend(); a1.grid(True)
    a2.semilogy(tl, label="Train"); a2.semilogy(vl, label="Val"); a2.legend(); a2.grid(True)
    fig.tight_layout(); fig.savefig(d/"training_history.png", dpi=150); plt.close(fig)

def find_latest_checkpoint(config):
    d = Path(config.OUTPUT_DIR) / config.CHECKPOINT_DIR
    fs = glob.glob(str(d / "checkpoint_epoch_*.pth"))
    if not fs:
        b = d / "best_model.pth"
        return str(b) if b.exists() else None
    fs.sort(key=lambda f: int(re.search(r"epoch_(\d+)", f).group(1)) if re.search(r"epoch_(\d+)", f) else 0)
    return fs[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    config = TrainingConfig()
    if args.epochs: config.NUM_EPOCHS = args.epochs

    ckpt_path = args.checkpoint or find_latest_checkpoint(config)
    if not ckpt_path:
        print("错误: 未找到 checkpoint!"); return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("="*60)
    print(f"  Resume Training v2 (22in → 6out, z-score)")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  Device: {device}")
    print("="*60)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    start_epoch = ckpt["epoch"]
    norm_stats = ckpt.get("norm_stats")
    print(f"  Epoch {start_epoch}, val_loss: {ckpt.get('val_loss','?')}")

    if norm_stats is None:
        ns_path = Path(config.OUTPUT_DIR) / "norm_stats.json"
        if ns_path.exists():
            with open(ns_path) as f: norm_stats = json.load(f)
            print(f"  Loaded norm_stats from {ns_path}")
        else:
            print("  ERROR: norm_stats not found!"); return

    print("\nLoading data...")
    train_ld, val_ld, test_ld, _ = create_robust_dataloaders(config, norm_stats)

    model = create_denoising_model(
        model_size=config.MODEL_SIZE, input_channels=len(config.INPUT_FEATURES),
        output_channels=config.OUTPUT_CHANNELS,
        use_skip_connections=config.USE_SKIP_CONNECTIONS, dropout=config.DROPOUT,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print("  ✓ Model loaded")

    criterion = create_loss_function(config.LOSS_FUNCTION)
    optimizer = create_optimizer(model, config)
    if args.lr:
        for pg in optimizer.param_groups: pg["lr"] = args.lr
    elif "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    scheduler = create_scheduler(optimizer, config)
    if scheduler and "scheduler_state_dict" in ckpt:
        try: scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        except: scheduler = create_scheduler(optimizer, config)

    train_losses = ckpt.get("train_losses", [])
    val_losses = ckpt.get("val_losses", [])
    best_val_loss = ckpt.get("best_val_loss", ckpt.get("val_loss", float("inf")))

    early_stopping = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE)
    early_stopping.best_loss = best_val_loss

    writer = SummaryWriter(Path(config.OUTPUT_DIR)/config.LOGS_DIR/f"resume_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    rem = config.NUM_EPOCHS - start_epoch
    print(f"\nEpoch {start_epoch+1} → {config.NUM_EPOCHS} ({rem} remaining)")
    print(f"  Best val: {best_val_loss:.6f}")
    print("-"*60)

    t0 = time.time()
    for epoch in range(start_epoch+1, config.NUM_EPOCHS+1):
        et = time.time()
        tl = train_epoch(model, train_ld, optimizer, criterion, device, epoch, config, writer)
        vl = validate_epoch(model, val_ld, criterion, device)
        if scheduler:
            scheduler.step(vl) if config.SCHEDULER_TYPE == "reduce_on_plateau" else scheduler.step()
        train_losses.append(tl); val_losses.append(vl)
        is_best = vl < best_val_loss
        if is_best: best_val_loss = vl
        writer.add_scalar("Train/EpochLoss", tl, epoch)
        writer.add_scalar("Val/Loss", vl, epoch)
        print(f"Epoch {epoch:2d}/{config.NUM_EPOCHS} | Train: {tl:.6f} | Val: {vl:.6f} | "
              f"Time: {time.time()-et:.1f}s{' ★' if is_best else ''}")
        save_checkpoint(model, optimizer, epoch, tl, vl, config, norm_stats,
                        scheduler, train_losses, val_losses, best_val_loss)
        if is_best:
            save_checkpoint(model, optimizer, epoch, tl, vl, config, norm_stats,
                            scheduler, train_losses, val_losses, best_val_loss, is_best=True)
        if early_stopping(vl, model):
            print(f"Early stopping @ epoch {epoch}"); break

    print("-"*60)
    print(f"Done! {(time.time()-t0)/60:.1f} min, best val: {best_val_loss:.6f}")
    test_l = validate_epoch(model, test_ld, criterion, device)
    print(f"Test loss: {test_l:.6f}")
    plot_training_history(train_losses, val_losses, config)
    writer.close()


if __name__ == "__main__":
    main()
