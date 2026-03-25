"""
evaluate_and_visualize.py  —  v2: 全文件滑窗推理 + 可视化
==========================================================

新功能: 加载整个 parquet 文件, 滑窗推理拼接, 显示完整时间范围

用法:
    # 全文件可视化 (默认前 5 对文件)
    python evaluate_and_visualize.py

    # 指定要画的文件对数量
    python evaluate_and_visualize.py --num_files 10

    # 指定 checkpoint
    python evaluate_and_visualize.py --checkpoint training_output/checkpoints/best_model.pth

    # 同时跑 test set 评估
    python evaluate_and_visualize.py --eval_test
"""

import argparse
import csv
import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import json

from timeseries_denoising import (
    create_dataloaders,
    create_denoising_model,
    DEFAULT_FEATURES,
    TARGET_FEATURES,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  加载模型
# ═══════════════════════════════════════════════════════════════════════════════

def load_model(checkpoint_path, device):
    """加载模型和 norm_stats"""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    norm_stats = ckpt.get("norm_stats")
    if norm_stats is None:
        ns_path = Path("training_output/norm_stats.json")
        if ns_path.exists():
            with open(ns_path) as f:
                norm_stats = json.load(f)
        else:
            raise FileNotFoundError("norm_stats not found")

    model = create_denoising_model(
        model_size="default", input_channels=22, output_channels=6,
        use_skip_connections=False, dropout=0.1,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"  Epoch: {ckpt.get('epoch','?')}, val_loss: {ckpt.get('val_loss','?')}")
    return model, norm_stats


def get_norm_tensors(norm_stats):
    """从 norm_stats 提取归一化张量"""
    all_mean = torch.tensor(norm_stats["mean"])
    all_std = torch.tensor(norm_stats["std"])
    target_indices = [DEFAULT_FEATURES.index(f) for f in TARGET_FEATURES]
    target_mean = all_mean[target_indices]
    target_std = all_std[target_indices]
    return all_mean, all_std, target_mean, target_std, target_indices


# ═══════════════════════════════════════════════════════════════════════════════
#  获取文件对列表
# ═══════════════════════════════════════════════════════════════════════════════

def get_xy_pairs(cases_csv="data/cases.csv", data_dir="parquet_data/"):
    """从 cases.csv 获取 (noisy_id, clean_id) 对, 只保留文件存在的"""
    no_osci_dict = {}
    pairs = []

    with open(cases_csv, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            pattern = "#".join(row[3:])
            if row[1] == "0":
                no_osci_dict[pattern] = int(row[0])
            else:
                if pattern in no_osci_dict:
                    nid = int(row[0])
                    cid = no_osci_dict[pattern]
                    np_ = os.path.join(data_dir, f"{nid}.parquet")
                    cp_ = os.path.join(data_dir, f"{cid}.parquet")
                    if os.path.exists(np_) and os.path.exists(cp_):
                        pairs.append((nid, cid))

    print(f"  Found {len(pairs)} valid file pairs")
    return pairs


# ═══════════════════════════════════════════════════════════════════════════════
#  全文件滑窗推理
# ═══════════════════════════════════════════════════════════════════════════════

def infer_full_file(
    model, noisy_id, clean_id, data_dir, norm_stats, device,
    window_size=20000, hop_size=10000, sampling_rate=10000,
):
    """
    对整个 parquet 文件做滑窗推理, 重叠部分取平均。

    Args:
        window_size: 窗口大小 (samples), 2s = 20000
        hop_size: 滑窗步长 (samples), 1s = 10000 (50% overlap → 重叠区取平均更平滑)

    Returns:
        t: 时间轴 (秒)
        noisy_real: (6, total_time) 真实值
        clean_real: (6, total_time) 真实值
        denoised_real: (6, total_time) 真实值
    """
    # 加载原始数据
    noisy_df = pd.read_parquet(os.path.join(data_dir, f"{noisy_id}.parquet"))
    clean_df = pd.read_parquet(os.path.join(data_dir, f"{clean_id}.parquet"))

    noisy_all = noisy_df[DEFAULT_FEATURES].values  # (total_time, 22)
    clean_all = clean_df[DEFAULT_FEATURES].values

    total_time = noisy_all.shape[0]

    # 归一化参数
    all_mean = np.array(norm_stats["mean"])   # (22,)
    all_std = np.array(norm_stats["std"])
    all_std = np.maximum(all_std, 1e-8)

    target_indices = [DEFAULT_FEATURES.index(f) for f in TARGET_FEATURES]
    target_mean = all_mean[target_indices]  # (6,)
    target_std = all_std[target_indices]

    # 准备输出缓冲区: 累加 + 计数 (用于重叠区取平均)
    denoised_sum = np.zeros((6, total_time))
    denoised_count = np.zeros(total_time)

    model.eval()
    n_windows = 0

    with torch.no_grad():
        start = 0
        while start + window_size <= total_time:
            end = start + window_size

            # 取窗口, 归一化
            noisy_win = noisy_all[start:end]  # (window_size, 22)
            noisy_norm = (noisy_win - all_mean) / all_std  # z-score
            noisy_tensor = torch.FloatTensor(noisy_norm.T).unsqueeze(0).to(device)  # (1, 22, W)

            # 推理
            out_norm = model(noisy_tensor).squeeze(0).cpu().numpy()  # (6, W)

            # 反归一化
            out_real = out_norm * target_std.reshape(6, 1) + target_mean.reshape(6, 1)

            # 累加到缓冲区
            denoised_sum[:, start:end] += out_real
            denoised_count[start:end] += 1

            start += hop_size
            n_windows += 1

    # 取平均 (重叠区)
    valid = denoised_count > 0
    denoised_real = np.zeros((6, total_time))
    denoised_real[:, valid] = denoised_sum[:, valid] / denoised_count[valid]

    # Noisy 和 Clean 的真实值 (只取 6 个 target channel)
    noisy_real = noisy_all[:, target_indices].T   # (6, total_time)
    clean_real = clean_all[:, target_indices].T

    # 时间轴
    if "time" in noisy_df.columns:
        t = noisy_df["time"].values
    else:
        t = np.arange(total_time) / sampling_rate

    print(f"    File pair ({noisy_id}, {clean_id}): {total_time} samples, "
          f"{n_windows} windows, {t[0]:.2f}s ~ {t[-1]:.2f}s")

    return t, noisy_real, clean_real, denoised_real, valid


# ═══════════════════════════════════════════════════════════════════════════════
#  可视化整个文件
# ═══════════════════════════════════════════════════════════════════════════════

def visualize_full_file(
    t, noisy_real, clean_real, denoised_real, valid,
    noisy_id, clean_id, save_dir, time_range=None,
):
    """
    可视化整个文件的推理结果。

    Args:
        time_range: (start_sec, end_sec) 只画这个时间范围, None=全部
    """
    if time_range is not None:
        mask = (t >= time_range[0]) & (t <= time_range[1])
    else:
        # 只画有推理结果的区域
        mask = valid

    t_plot = t[mask]
    nx = noisy_real[:, mask]
    cy = clean_real[:, mask]
    dy = denoised_real[:, mask]

    duration = t_plot[-1] - t_plot[0] if len(t_plot) > 0 else 0
    real_mse = ((dy - cy) ** 2).mean()

    # ── 三列对比 ──
    fig, axes = plt.subplots(6, 3, figsize=(30, 24))
    fig.suptitle(
        f"File pair ({noisy_id} → {clean_id}) — "
        f"{t_plot[0]:.1f}s ~ {t_plot[-1]:.1f}s — MSE: {real_mse:.2f}",
        fontsize=14, y=1.01
    )
    for row in range(6):
        for col, (data, title, color) in enumerate([
            (nx[row], "Noisy", "tab:red"),
            (cy[row], "Clean", "tab:blue"),
            (dy[row], "Denoised", "tab:green"),
        ]):
            ax = axes[row, col]
            ax.plot(t_plot, data, color=color, linewidth=0.3, alpha=0.8)
            ax.set_title(f"{TARGET_FEATURES[row]} — {title}", fontsize=10)
            ax.set_xlabel("Time (s)")
            ax.grid(True, alpha=0.3)
    plt.tight_layout()

    suffix = ""
    if time_range:
        suffix = f"_{time_range[0]:.0f}s_{time_range[1]:.0f}s"
    plt.savefig(save_dir / f"full_{noisy_id}{suffix}_compare.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── Overlay ──
    fig, axes = plt.subplots(6, 1, figsize=(24, 20))
    fig.suptitle(
        f"File ({noisy_id} → {clean_id}) — Clean vs Denoised — "
        f"{t_plot[0]:.1f}s ~ {t_plot[-1]:.1f}s",
        fontsize=14, y=1.01
    )
    for row in range(6):
        ax = axes[row]
        ax.plot(t_plot, cy[row], color='tab:blue', linewidth=0.3, alpha=0.7, label='Clean')
        ax.plot(t_plot, dy[row], color='tab:green', linewidth=0.3, alpha=0.7, label='Denoised')
        feat_mse = ((dy[row] - cy[row]) ** 2).mean()
        ax.set_title(f"{TARGET_FEATURES[row]}  (MSE: {feat_mse:.4f})", fontsize=10)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / f"full_{noisy_id}{suffix}_overlay.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── Residual ──
    fig, axes = plt.subplots(6, 1, figsize=(24, 14))
    fig.suptitle(f"File ({noisy_id} → {clean_id}) — Residual", fontsize=14, y=1.01)
    for row in range(6):
        r = dy[row] - cy[row]
        ax = axes[row]
        ax.plot(t_plot, r, color='tab:purple', linewidth=0.3)
        ax.set_title(f"{TARGET_FEATURES[row]} (mean={r.mean():.4f}, std={r.std():.4f})")
        ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / f"full_{noisy_id}{suffix}_residual.png", dpi=150, bbox_inches="tight")
    plt.close()

    return real_mse


# ═══════════════════════════════════════════════════════════════════════════════
#  Test set 评估 (可选)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_test(model, norm_stats, device):
    """用 dataloader 做 test set 评估"""
    dataset_config = {
        "data_dir": "parquet_data/",
        "cases_csv_path": "data/cases.csv",
        "window_size_seconds": 2.0,
        "sampling_rate": 10000,
        "discard_start_seconds": 0.5,
        "noise_start_seconds": 0.9,
        "noise_end_seconds": 10.0,
        "overlap_ratio": 0.5,
        "features": DEFAULT_FEATURES,
        "target_features": TARGET_FEATURES,
        "norm_stats": norm_stats,
        "verbose": False,
    }
    _, _, test_ld, _ = create_dataloaders(
        dataset_kwargs=dataset_config, batch_size=16, num_workers=0, random_seed=42,
    )

    criterion = nn.MSELoss()
    total, n = 0.0, 0
    per_feat = np.zeros(6)
    with torch.no_grad():
        for noisy, clean in test_ld:
            noisy, clean = noisy.to(device), clean.to(device)
            out = model(noisy)
            total += criterion(out, clean).item() * noisy.size(0)
            n += noisy.size(0)
            per_feat += ((out - clean)**2).mean(dim=(0,2)).cpu().numpy() * noisy.size(0)
    per_feat /= n

    print(f"\n{'='*50}")
    print(f"  Test Set (normalized space)")
    print(f"{'='*50}")
    print(f"  MSE: {total/n:.6f}, Samples: {n}")
    for f, m in zip(TARGET_FEATURES, per_feat):
        print(f"    {f:<6s}  MSE={m:.6f}")
    return total/n, per_feat


# ═══════════════════════════════════════════════════════════════════════════════
#  主函数
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="全文件滑窗推理 + 可视化")
    parser.add_argument("--checkpoint", default="training_output/checkpoints/best_model.pth")
    parser.add_argument("--num_files", type=int, default=5, help="可视化多少对文件")
    parser.add_argument("--eval_test", action="store_true", help="同时做 test set 评估")
    parser.add_argument("--time_range", type=float, nargs=2, default=None,
                        help="只画指定时间范围, 例如 --time_range 5 15")
    parser.add_argument("--data_dir", default="parquet_data/")
    parser.add_argument("--cases_csv", default="data/cases.csv")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")

    # 加载模型
    model, norm_stats = load_model(args.checkpoint, device)

    save_dir = Path("training_output/evaluation")
    save_dir.mkdir(parents=True, exist_ok=True)

    # Test set 评估 (可选)
    if args.eval_test:
        evaluate_test(model, norm_stats, device)

    # 获取文件对
    pairs = get_xy_pairs(args.cases_csv, args.data_dir)

    # 均匀选取文件对
    n_files = min(args.num_files, len(pairs))
    indices = np.linspace(0, len(pairs) - 1, n_files, dtype=int)
    selected = [pairs[i] for i in indices]

    time_range = tuple(args.time_range) if args.time_range else None

    print(f"\nFull-file inference on {n_files} file pairs...")
    all_mse = []

    for noisy_id, clean_id in selected:
        t, noisy_real, clean_real, denoised_real, valid = infer_full_file(
            model, noisy_id, clean_id, args.data_dir, norm_stats, device,
            window_size=20000, hop_size=10000,
        )

        # 全范围可视化
        mse = visualize_full_file(
            t, noisy_real, clean_real, denoised_real, valid,
            noisy_id, clean_id, save_dir, time_range=time_range,
        )
        all_mse.append(mse)

    print(f"\n{'='*50}")
    print(f"  Summary: {n_files} files")
    print(f"  Mean MSE (real values): {np.mean(all_mse):.2f}")
    print(f"  All saved to: {save_dir}/")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
