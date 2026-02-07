"""
AFM 信号离线变点检测（PELT + ruptures）
- 读取 data.csv 第二列信号
- 标准化（StandardScaler）
- 搜索 penalty，使分段数量符合物理观察
- 输出分界点索引，并可视化分段结果
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
import ruptures as rpt
from sklearn.preprocessing import StandardScaler
try:
    from joblib import Parallel, delayed
    _JOBLIB_AVAILABLE = True
except Exception:
    _JOBLIB_AVAILABLE = False
try:
    from tqdm import tqdm
    _TQDM_AVAILABLE = True
except Exception:
    _TQDM_AVAILABLE = False

warnings.filterwarnings("ignore")

# 中文字体（如系统无中文字体，仍可显示英文）
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class PenaltySearchResult:
    penalty: float
    penalties: np.ndarray
    n_segments: np.ndarray


def load_signal(filepath: str) -> Tuple[np.ndarray, np.ndarray | None]:
    data = np.genfromtxt(filepath, delimiter=",")
    if data.ndim == 1:
        if data.size == 0:
            raise ValueError("数据为空")
        raise ValueError("数据至少需要两列，第二列为信号")
    if data.shape[1] < 2:
        raise ValueError("数据至少需要两列，第二列为信号")

    signal = data[:, 1]
    labels = None
    if data.shape[1] >= 3:
        labels = data[:, 2]
    return signal, labels


def standardize_signal(signal: np.ndarray) -> np.ndarray:
    scaler = StandardScaler()
    return scaler.fit_transform(signal.reshape(-1, 1)).ravel()


def search_penalty(
    signal: np.ndarray,
    model: str = "rbf",
    n_samples: int = 40,
    penalty_range: Tuple[float, float] = (0.1, 50.0),
    target_segments: Tuple[int, int] = (3, 8),
) -> PenaltySearchResult:
    penalties = np.linspace(penalty_range[0], penalty_range[1], n_samples)
    def _eval_penalty(pen: float) -> int:
        algo = rpt.Pelt(model=model).fit(signal)
        bkps = algo.predict(pen=pen)
        return len(bkps)

    def _parallel_eval_with_tqdm(pens: np.ndarray) -> List[int]:
        from joblib import parallel

        class _TqdmBatchCompletionCallback(parallel.BatchCompletionCallBack):
            def __init__(self, *args, **kwargs):
                self._tqdm = kwargs.pop("tqdm_bar")
                super().__init__(*args, **kwargs)

            def __call__(self, *args, **kwargs):
                self._tqdm.update(n=self.batch_size)
                return super().__call__(*args, **kwargs)

        old_callback = parallel.BatchCompletionCallBack
        try:
            with tqdm(total=len(pens), desc="Penalty search", unit="pen") as pbar:
                parallel.BatchCompletionCallBack = (
                    lambda *a, **k: _TqdmBatchCompletionCallback(*a, tqdm_bar=pbar, **k)
                )
                return Parallel(n_jobs=-1, prefer="threads")(
                    delayed(_eval_penalty)(float(p)) for p in pens
                )
        finally:
            parallel.BatchCompletionCallBack = old_callback

    if _JOBLIB_AVAILABLE and len(penalties) > 1:
        if _TQDM_AVAILABLE:
            n_segments = _parallel_eval_with_tqdm(penalties)
        else:
            n_segments = Parallel(n_jobs=-1, prefer="threads")(
                delayed(_eval_penalty)(float(p)) for p in penalties
            )
    else:
        if _TQDM_AVAILABLE:
            n_segments = [_eval_penalty(float(p)) for p in tqdm(penalties, desc="Penalty search", unit="pen")]
        else:
            n_segments = [_eval_penalty(float(p)) for p in penalties]

    n_segments = np.asarray(n_segments, dtype=int)

    # 选择第一个进入目标分段数量范围的惩罚值
    best_idx = None
    for i, n_seg in enumerate(n_segments):
        if target_segments[0] <= n_seg <= target_segments[1]:
            best_idx = i
            break

    # 如果没有进入范围，选择最接近目标区间中点的惩罚
    if best_idx is None:
        target_mid = (target_segments[0] + target_segments[1]) / 2.0
        best_idx = int(np.argmin(np.abs(n_segments - target_mid)))

    return PenaltySearchResult(
        penalty=float(penalties[best_idx]),
        penalties=penalties,
        n_segments=n_segments,
    )


def detect_bkps(signal: np.ndarray, penalty: float, model: str = "rbf") -> List[int]:
    algo = rpt.Pelt(model=model).fit(signal)
    bkps = algo.predict(pen=penalty)
    return [int(b) for b in bkps]


def visualize(signal: np.ndarray, bkps: List[int], title: str, output: str) -> None:
    rpt.display(signal, bkps, figsize=(12, 5))
    plt.title(title, fontsize=12, fontweight="bold")
    plt.xlabel("Sample Index")
    plt.ylabel("Signal (normalized)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=200, bbox_inches="tight")


def print_segments(signal: np.ndarray, bkps: List[int]) -> None:
    points = [0] + bkps
    for i in range(len(points) - 1):
        start, end = points[i], points[i + 1]
        seg = signal[start:end]
        print(f"段 {i+1}: [{start}, {end})  长度={end-start}  均值={seg.mean():.4f}  标准差={seg.std():.4f}")


def compute_accuracy(labels_true: np.ndarray, bkps: List[int]) -> float:
    if labels_true is None:
        return float("nan")
    labels_true = np.asarray(labels_true, dtype=float)
    valid = np.isfinite(labels_true)
    if not np.any(valid):
        return float("nan")

    labels_true = labels_true.astype(int)
    pred = np.zeros_like(labels_true)

    points = [0] + bkps
    for i in range(len(points) - 1):
        start, end = points[i], points[i + 1]
        seg_labels = labels_true[start:end]
        if seg_labels.size == 0:
            continue
        ones = int(np.sum(seg_labels == 1))
        zeros = int(np.sum(seg_labels == 0))
        pred_label = 1 if ones >= zeros else 0
        pred[start:end] = pred_label

    acc = float(np.mean(pred[valid] == labels_true[valid]))
    return acc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AFM 信号离线变点检测 (PELT + ruptures)")
    parser.add_argument("--input", required=True, help="Path to data.csv")
    parser.add_argument("--model", default="rbf", choices=["rbf", "normal"], help="Cost model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    filepath = args.input
    model = args.model  # 也可替换为 "normal"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("outputs") / "cpd" / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    signal_raw, labels_true = load_signal(filepath)
    signal = standardize_signal(signal_raw)

    # 搜索 penalty
    search = search_penalty(
        signal,
        model=model,
        n_samples=50,
        penalty_range=(0.1, 50.0),
        target_segments=(3, 8),
    )

    print(f"最优 penalty: {search.penalty:.2f}")

    # 检测变点
    bkps = detect_bkps(signal, search.penalty, model=model)
    changepoints = [b for b in bkps if b != len(signal)]

    # print(f"分界点索引（含末端）: {bkps}")
    # print(f"变点索引（不含末端）: {changepoints}")

    # 打印各段统计
    # print_segments(signal, bkps)

    if labels_true is not None:
        acc = compute_accuracy(labels_true, bkps)
        if np.isfinite(acc):
            print(f"识别准确度: {acc * 100:.2f}%")
        else:
            print("识别准确度: 标签不可用")

    # 可视化
    visualize(
        signal,
        bkps,
        title=f"AFM Change Point Detection (PELT, model={model}, penalty={search.penalty:.2f})",
        output=str(output_dir / "changepoint_detection_result.png"),
    )

    # 保存结果
    result = {
        "model": model,
        "penalty": search.penalty,
        "bkps": bkps,
        "changepoints": changepoints,
        "accuracy": None,
        "penalty_grid": search.penalties.tolist(),
        "n_segments": search.n_segments.tolist(),
    }
    if labels_true is not None:
        acc = compute_accuracy(labels_true, bkps)
        result["accuracy"] = None if not np.isfinite(acc) else acc
    with open(output_dir / "changepoint_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"结果已保存: {output_dir / 'changepoint_results.json'}")
    print(f"可视化已保存: {output_dir / 'changepoint_detection_result.png'}")


if __name__ == "__main__":
    main()
