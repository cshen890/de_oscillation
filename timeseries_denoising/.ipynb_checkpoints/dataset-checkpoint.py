import os
import csv
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, Tuple, Optional, List
import json


# 22 input features
DEFAULT_FEATURES = [
    'Ua', 'Ia', 'Ub', 'Ib', 'Uc', 'Ic',
    'Ua__delay_0p1s', 'Ua__delay_0p2s', 'Ua__delay_0p3s', 'Ua__delay_0p5s',
    'Ua__delay_1s', 'Ua__delay_2s', 'Ua__delay_5s', 'Ua__delay_10s',
    'Ia__delay_0p1s', 'Ia__delay_0p2s', 'Ia__delay_0p3s', 'Ia__delay_0p5s',
    'Ia__delay_1s', 'Ia__delay_2s', 'Ia__delay_5s', 'Ia__delay_10s',
]

# 6 output features (当前值)
TARGET_FEATURES = ['Ua', 'Ia', 'Ub', 'Ib', 'Uc', 'Ic']


class TimeseriesDenoisingDataset(Dataset):
    """
    Dataset for timeseries denoising.

    v2 改动:
      - 新增 target_features: 输出只取这些列 (默认前 6 个)
      - 新增 z-score 归一化: 输入输出都归一化, 推理后反归一化还原
      - noisy 返回 22ch, clean 返回 6ch (或指定的 target_features)
    """

    def __init__(
        self,
        data_dir: str = "parquet_data/",
        cases_csv_path: str = "data/cases.csv",
        window_size_seconds: float = 2.0,
        sampling_rate: int = 10000,
        discard_start_seconds: float = 0.5,
        noise_start_seconds: float = 0.9,
        noise_end_seconds: float = 10.0,
        stride_seconds: Optional[float] = None,
        overlap_ratio: Optional[float] = None,
        features: Optional[List[str]] = None,
        target_features: Optional[List[str]] = None,
        norm_stats: Optional[Dict] = None,
        auto_detect_features: bool = False,
        verbose: bool = True,
    ):
        """
        Args:
            features: 输入特征列表 (22 columns), 模型输入
            target_features: 输出特征列表 (6 columns), 模型输出 & loss 计算
                             必须是 features 的子集且在前面
                             如果 None, 和 features 一样 (向后兼容)
            norm_stats: {"mean": [22 floats], "std": [22 floats]} z-score 归一化参数
                        如果 None, 不做归一化
        """
        self.data_dir = data_dir
        self.sampling_rate = sampling_rate
        self.window_size_samples = int(window_size_seconds * sampling_rate)
        self.discard_start_samples = int(discard_start_seconds * sampling_rate)
        self.noise_start_samples = int(noise_start_seconds * sampling_rate)
        self.noise_end_samples = int(noise_end_seconds * sampling_rate)
        self.verbose = verbose

        # Input features (22)
        if features is not None:
            self.features = features
        elif auto_detect_features:
            self.features = self._auto_detect_features()
        else:
            self.features = DEFAULT_FEATURES

        # Output/target features (6)
        if target_features is not None:
            self.target_features = target_features
        else:
            self.target_features = self.features  # 向后兼容: 输出 = 输入

        # 找到 target 在 features 中的索引
        self.target_indices = [self.features.index(f) for f in self.target_features]

        # Z-score normalization
        self.norm_stats = norm_stats
        if norm_stats is not None:
            self.norm_mean = torch.FloatTensor(norm_stats["mean"])  # (22,)
            self.norm_std = torch.FloatTensor(norm_stats["std"])    # (22,)
            # 防止除零
            self.norm_std = torch.clamp(self.norm_std, min=1e-8)
        else:
            self.norm_mean = None
            self.norm_std = None

        # Stride
        if stride_seconds is not None:
            self.stride_samples = int(stride_seconds * sampling_rate)
        elif overlap_ratio is not None:
            self.stride_samples = int(self.window_size_samples * (1 - overlap_ratio))
        else:
            self.stride_samples = self.window_size_samples

        self.xy_pairs = self._create_xy_mapping(cases_csv_path)
        self.window_indices = self._create_window_indices()

        if self.verbose:
            print(f"Dataset initialized:")
            print(f"  - {len(self.xy_pairs)} file pairs")
            print(f"  - {len(self.window_indices)} windows")
            print(f"  - Input features: {len(self.features)} columns")
            print(f"  - Target features: {len(self.target_features)} columns → {self.target_features}")
            print(f"  - Normalization: {'z-score' if norm_stats else 'none'}")

    def _auto_detect_features(self) -> List[str]:
        for fname in os.listdir(self.data_dir):
            if fname.endswith(".parquet"):
                df = pd.read_parquet(os.path.join(self.data_dir, fname))
                cols = [c for c in df.columns if c.lower() != "time"]
                if self.verbose:
                    print(f"Auto-detected {len(cols)} features from {fname}")
                return cols
        raise FileNotFoundError(f"No parquet files in {self.data_dir}")

    def _create_xy_mapping(self, cases_csv_path: str) -> Dict[int, int]:
        no_osci_dict = {}
        xy_pair = {}
        with open(cases_csv_path, "r", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                pattern = "#".join(row[3:])
                if row[1] == "0":
                    if pattern in no_osci_dict and self.verbose:
                        print("Warning: Duplicated pattern for clean files")
                    no_osci_dict[pattern] = int(row[0])
                else:
                    if pattern in no_osci_dict:
                        xy_pair[int(row[0])] = no_osci_dict[pattern]
        if self.verbose:
            print(f"Created {len(xy_pair)} XY pairs from CSV")
        return xy_pair

    def _create_window_indices(self) -> List[Tuple[int, int, int]]:
        window_indices = []
        missing = 0
        for noisy_id, clean_id in self.xy_pairs.items():
            np_ = os.path.join(self.data_dir, f"{noisy_id}.parquet")
            cp_ = os.path.join(self.data_dir, f"{clean_id}.parquet")
            if not (os.path.exists(np_) and os.path.exists(cp_)):
                missing += 1
                continue
            start = max(self.discard_start_samples, self.noise_start_samples)
            end = self.noise_end_samples
            s = start
            while s + self.window_size_samples <= end:
                window_indices.append((noisy_id, clean_id, s))
                s += self.stride_samples
        if missing > 0 and self.verbose:
            print(f"Warning: {missing} file pairs missing")
        return window_indices

    def _load_file_data(self, file_id: int) -> np.ndarray:
        path = os.path.join(self.data_dir, f"{file_id}.parquet")
        df = pd.read_parquet(path)
        return df[self.features].values  # (time, 22)

    def __len__(self):
        return len(self.window_indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            noisy: (input_features, time) — 22 channels, 归一化后
            clean: (target_features, time) — 6 channels, 归一化后
        """
        noisy_id, clean_id, start = self.window_indices[idx]
        noisy_data = self._load_file_data(noisy_id)
        clean_data = self._load_file_data(clean_id)

        end = start + self.window_size_samples
        noisy_window = noisy_data[start:end]  # (time, 22)
        clean_window = clean_data[start:end]  # (time, 22)

        # 转为 tensor, shape: (features, time)
        noisy_tensor = torch.FloatTensor(noisy_window.T)  # (22, time)
        clean_tensor = torch.FloatTensor(clean_window.T)  # (22, time)

        # Z-score 归一化
        if self.norm_mean is not None:
            mean = self.norm_mean.unsqueeze(1)  # (22, 1)
            std = self.norm_std.unsqueeze(1)    # (22, 1)
            noisy_tensor = (noisy_tensor - mean) / std
            clean_tensor = (clean_tensor - mean) / std

        # Target: 只取前 6 个 (或 target_indices 指定的)
        clean_target = clean_tensor[self.target_indices]  # (6, time)

        return noisy_tensor, clean_target


def compute_normalization_stats(
    data_dir: str = "parquet_data/",
    cases_csv_path: str = "data/cases.csv",
    features: List[str] = None,
    max_files: int = 200,
    save_path: Optional[str] = None,
) -> Dict:
    """
    从训练数据中计算每个 feature 的 mean 和 std。

    只用 clean 文件计算 (无噪声的真实分布), 取前 max_files 个文件采样。

    Returns:
        {"mean": [22 floats], "std": [22 floats], "features": [22 strings]}
    """
    if features is None:
        features = DEFAULT_FEATURES

    print(f"Computing normalization stats from clean files...")

    # 找所有 clean file ids
    clean_ids = []
    with open(cases_csv_path, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if row[1] == "0":
                clean_ids.append(int(row[0]))

    # 在线计算 mean 和 std (Welford's algorithm)
    n_total = 0
    running_sum = np.zeros(len(features))
    running_sum_sq = np.zeros(len(features))

    count = 0
    for fid in clean_ids:
        path = os.path.join(data_dir, f"{fid}.parquet")
        if not os.path.exists(path):
            continue
        df = pd.read_parquet(path)
        vals = df[features].values  # (time, features)

        running_sum += vals.sum(axis=0)
        running_sum_sq += (vals ** 2).sum(axis=0)
        n_total += vals.shape[0]
        count += 1

        if count >= max_files:
            break

    mean = running_sum / n_total
    std = np.sqrt(running_sum_sq / n_total - mean ** 2)
    std = np.maximum(std, 1e-8)  # 防止除零

    stats = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "features": features,
        "n_files": count,
        "n_samples": int(n_total),
    }

    print(f"  Computed from {count} files, {n_total:,} samples")
    print(f"  Feature stats:")
    for i, f in enumerate(features):
        print(f"    {f:<25s}  mean={mean[i]:>10.4f}  std={std[i]:>10.4f}")

    if save_path:
        with open(save_path, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"  Saved to: {save_path}")

    return stats


def create_dataloaders(
    dataset_kwargs: dict,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    batch_size: int = 16,
    num_workers: int = 4,
    shuffle: bool = True,
    random_seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, 'TimeseriesDenoisingDataset']:
    """Create train, val, test dataloaders."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    full_dataset = TimeseriesDenoisingDataset(**dataset_kwargs)

    total = len(full_dataset)
    train_size = int(train_ratio * total)
    val_size = int(val_ratio * total)
    test_size = total - train_size - val_size

    torch.manual_seed(random_seed)
    train_ds, val_ds, test_ds = torch.utils.data.random_split(
        full_dataset, [train_size, val_size, test_size]
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    print(f"Created dataloaders:")
    print(f"  Train: {len(train_ds)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_ds)} samples, {len(val_loader)} batches")
    print(f"  Test:  {len(test_ds)} samples, {len(test_loader)} batches")

    return train_loader, val_loader, test_loader, full_dataset
