#!/usr/bin/env python3
"""
Segment AFM stick-slip data into sawtooth vs noise using spectral entropy + Otsu.

Usage:
  python segment_stick_slip.py --input data.csv
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import detrend, welch, medfilt


@dataclass
class SegmentResult:
    x: np.ndarray
    y: np.ndarray
    entropy: np.ndarray
    threshold: float
    labels_full: np.ndarray
    labels_smooth: np.ndarray


def clean_signal(y: np.ndarray) -> np.ndarray:
    """Replace NaN/Inf with linear interpolation (edge-filled)."""
    y = np.asarray(y, dtype=float).reshape(-1)
    finite_mask = np.isfinite(y)
    if not finite_mask.any():
        raise ValueError("Input signal contains only NaN/Inf values.")
    if finite_mask.all():
        return y
    idx = np.arange(y.size)
    y_clean = y.copy()
    y_clean[~finite_mask] = np.interp(idx[~finite_mask], idx[finite_mask], y[finite_mask])
    return y_clean


def estimate_window_size(y: np.ndarray, min_size: int = 10) -> int:
    """Estimate window size as ~2 periods from dominant frequency."""
    y0 = detrend(y)
    n = len(y0)
    if n < 4:
        return max(min_size, n)
    spectrum = np.abs(np.fft.rfft(y0))
    if spectrum.size <= 1:
        return max(min_size, n)
    spectrum[0] = 0
    peak_idx = int(np.argmax(spectrum))
    if peak_idx <= 0:
        return max(min_size, n)
    period = n / peak_idx
    win = int(max(min_size, round(2 * period)))
    return min(win, n)


def spectral_entropy_window(y: np.ndarray, nperseg: int) -> float:
    """Compute spectral entropy for a 1D window."""
    freqs, psd = welch(y, nperseg=nperseg, scaling="density")
    psd = np.asarray(psd, dtype=float)
    psd_sum = psd.sum()
    if psd_sum == 0:
        return 0.0
    p = psd / psd_sum
    p = np.clip(p, 1e-12, 1.0)
    h = -np.sum(p * np.log2(p))
    h /= np.log2(len(p))
    return float(h)


def compute_entropy_series(
    y: np.ndarray, window_size: int, step_size: int
) -> np.ndarray:
    """Compute spectral entropy for each sliding window (with detrend)."""
    n = len(y)
    if window_size > n:
        window_size = n
    nperseg = min(256, max(8, window_size))
    starts = list(range(0, n - window_size + 1, step_size))

    def _entropy_for_start(start: int) -> float:
        window = detrend(y[start : start + window_size])
        return spectral_entropy_window(window, nperseg=nperseg)

    cpu_count = os.cpu_count() or 1
    if cpu_count > 1 and len(starts) >= cpu_count * 4:
        with ThreadPoolExecutor(max_workers=cpu_count) as executor:
            entropies = list(executor.map(_entropy_for_start, starts, chunksize=8))
    else:
        entropies = [_entropy_for_start(start) for start in starts]

    return np.asarray(entropies, dtype=float)


def otsu_threshold(values: np.ndarray, nbins: int = 256) -> float:
    """Compute Otsu threshold for 1D array without external deps."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    vmin, vmax = float(v.min()), float(v.max())
    if vmin == vmax:
        return vmin
    hist, bin_edges = np.histogram(v, bins=nbins, range=(vmin, vmax))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]
    mean1 = np.cumsum(hist * bin_centers)
    mean2 = (np.cumsum((hist * bin_centers)[::-1])[::-1])
    valid = (weight1 > 0) & (weight2 > 0)
    mean1 = np.divide(mean1, weight1, out=np.zeros_like(mean1, dtype=float), where=weight1 > 0)
    mean2 = np.divide(mean2, weight2, out=np.zeros_like(mean2, dtype=float), where=weight2 > 0)
    between = weight1 * weight2 * (mean1 - mean2) ** 2
    if not np.any(valid):
        return float(v.mean())
    idx = int(np.argmax(between))
    return float(bin_centers[idx])


def expand_labels(labels_window: np.ndarray, n: int, window_size: int) -> np.ndarray:
    """Map window labels to full-length sample labels by padding."""
    m = len(labels_window)
    pad_left = window_size // 2
    pad_right = n - (pad_left + m)
    if pad_right < 0:
        pad_right = 0
    labels_full = np.pad(labels_window, (pad_left, pad_right), mode="edge")
    return labels_full[:n]


def segment_signal(
    x: np.ndarray,
    y: np.ndarray,
    window_size: int,
    step_size: int,
    median_kernel: int,
) -> SegmentResult:
    entropy = compute_entropy_series(y, window_size=window_size, step_size=step_size)
    threshold = otsu_threshold(entropy)
    labels_window = (entropy >= threshold).astype(int)
    labels_full = expand_labels(labels_window, n=len(y), window_size=window_size)
    if median_kernel % 2 == 0:
        median_kernel += 1
    labels_smooth = medfilt(labels_full, kernel_size=median_kernel)
    return SegmentResult(
        x=x,
        y=y,
        entropy=entropy,
        threshold=threshold,
        labels_full=labels_full,
        labels_smooth=labels_smooth,
    )


def plot_segments(result: SegmentResult, output: str | None = None) -> None:
    x = result.x
    y = result.y
    labels = result.labels_smooth

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, y, color="black", linewidth=1.0, label="Signal")

    # background shading
    state_colors = {0: "#cfe8ff", 1: "#ffd6d6"}
    start_idx = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start_idx]:
            state = int(labels[start_idx])
            ax.axvspan(
                x[start_idx],
                x[i - 1],
                color=state_colors.get(state, "#eeeeee"),
                alpha=0.6,
                linewidth=0,
            )
            start_idx = i

    ax.set_xlabel("Displacement")
    ax.set_ylabel("Vertical Signal")
    ax.set_title("Stick-slip segmentation (State 0: sawtooth, State 1: noise)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()

    if output:
        fig.savefig(output, dpi=200)
    else:
        plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Segment AFM stick-slip data.")
    parser.add_argument("--input", default="data.csv", help="Path to data.csv")
    parser.add_argument("--window-size", type=int, default=0, help="Sliding window size")
    parser.add_argument("--step-size", type=int, default=1, help="Step size (default 1)")
    parser.add_argument("--median-kernel", type=int, default=9, help="Median filter kernel size")
    parser.add_argument("--output", default="", help="Output plot path (optional)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.input, "r", encoding="utf-8") as f:
        first_data_line = ""
        for line in f:
            if line.strip():
                first_data_line = line.strip()
                break
    num_cols = first_data_line.count(",") + 1 if first_data_line else 0

    y = np.genfromtxt(args.input, delimiter=",", usecols=[1])
    y = clean_signal(y)
    x = np.arange(len(y), dtype=float)

    window_size = args.window_size if args.window_size > 0 else estimate_window_size(y)
    result = segment_signal(
        x=x,
        y=y,
        window_size=window_size,
        step_size=args.step_size,
        median_kernel=args.median_kernel,
    )
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path("outputs") / "spectral-entropy" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    output = args.output.strip()
    if output:
        output_path = Path(output)
    else:
        output_path = out_dir / "segmentation.png"

    plot_segments(result, output=str(output_path))

    if num_cols >= 3:
        try:
            labels_manual = np.genfromtxt(args.input, delimiter=",", usecols=[2])
            labels_manual = np.asarray(labels_manual).reshape(-1)
            if labels_manual.size == result.labels_smooth.size:
                mask = np.isfinite(labels_manual)
                if mask.any():
                    labels_manual = labels_manual[mask].astype(int)
                    labels_pred = (1 - result.labels_smooth[mask]).astype(int)
                    accuracy = float((labels_manual == labels_pred).mean())
                    print(f"Manual label accuracy: {accuracy:.4f}")
        except Exception:
            pass


if __name__ == "__main__":
    main()
