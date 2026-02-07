#!/usr/bin/env python3
"""AFM stick-slip vs noise labeling using a 2-state Gaussian HMM."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
import matplotlib.pyplot as plt


@dataclass
class Segment:
    state: int
    start_idx: int
    end_idx: int
    start_x: float
    end_x: float

    @property
    def length(self) -> float:
        return self.end_x - self.start_x


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, header=None, encoding="utf-8-sig")
    df = df.dropna(how="all").reset_index(drop=True)
    return df


def extract_xy_and_labels(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if df.shape[1] == 0:
        raise ValueError("Input CSV has no columns.")

    if df.shape[1] == 1:
        y = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy()
        x = np.arange(len(y), dtype=float)
        labels_true = None
        valid = np.isfinite(y)
        return x[valid], y[valid], labels_true

    first_col_all_nan = df.iloc[:, 0].isna().all()
    if first_col_all_nan:
        y = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy()
        x = np.arange(len(y), dtype=float)
    else:
        x = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy()
        y = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy()

    labels_true = None
    if df.shape[1] >= 3 and not df.iloc[:, 2].isna().all():
        labels_true = pd.to_numeric(df.iloc[:, 2], errors="coerce").to_numpy()

    valid = np.isfinite(y)
    if x.shape[0] == valid.shape[0]:
        x = x[valid]
    y = y[valid]
    if labels_true is not None and labels_true.shape[0] == valid.shape[0]:
        labels_true = labels_true[valid].astype(int)

    return x, y, labels_true


def rolling_std_feature(y: pd.Series, window: int) -> np.ndarray:
    # Rolling STD as observation feature (1D)
    feat = y.rolling(window=window, min_periods=window).std()
    # fill initial NaNs with first valid value to keep length
    feat = feat.bfill()
    return feat.to_numpy().reshape(-1, 1)


def fit_hmm(features: np.ndarray, random_state: int = 42) -> GaussianHMM:
    model = GaussianHMM(
        n_components=2,
        covariance_type="full",
        n_iter=200,
        random_state=random_state,
    )
    model.fit(features)
    return model


def decode_states(model: GaussianHMM, features: np.ndarray) -> np.ndarray:
    # Viterbi decoding for full sequence
    states = model.predict(features)
    return states.astype(int)


def compute_segments(x: np.ndarray, states: np.ndarray) -> List[Segment]:
    segments: List[Segment] = []
    if len(states) == 0:
        return segments

    start_idx = 0
    current_state = states[0]
    for i in range(1, len(states)):
        if states[i] != current_state:
            segments.append(
                Segment(
                    state=int(current_state),
                    start_idx=start_idx,
                    end_idx=i - 1,
                    start_x=float(x[start_idx]),
                    end_x=float(x[i - 1]),
                )
            )
            start_idx = i
            current_state = states[i]

    segments.append(
        Segment(
            state=int(current_state),
            start_idx=start_idx,
            end_idx=len(states) - 1,
            start_x=float(x[start_idx]),
            end_x=float(x[-1]),
        )
    )
    return segments


def print_segments(segments: List[Segment]) -> None:
    print("Segments (state, start_idx, end_idx, start_x, end_x, length):")
    for seg in segments:
        print(
            f"State {seg.state}: idx {seg.start_idx}-{seg.end_idx}, "
            f"x {seg.start_x:.5f}-{seg.end_x:.5f}, length {seg.length:.5f}"
        )


def plot_results(x: np.ndarray, y: np.ndarray, states: np.ndarray, output_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.plot(x, y, color="tab:blue", linewidth=1)
    ax1.set_title("AFM Signal")
    ax1.set_ylabel("Signal")

    ax2.imshow(
        states[np.newaxis, :],
        aspect="auto",
        cmap="viridis",
        interpolation="nearest",
        extent=[x.min(), x.max(), 0, 1],
    )
    ax2.set_title("HMM Predicted States (0: Stick-slip, 1: Noise)")
    ax2.set_xlabel("Displacement")
    ax2.set_yticks([])

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="2-state Gaussian HMM labeling for AFM data")
    parser.add_argument("--input", default="data/data.csv", help="Path to data.csv")
    parser.add_argument("--window", type=int, default=15, help="Rolling STD window size (10-20 recommended)")
    parser.add_argument("--random-state", type=int, default=42, help="Random state for HMM")
    args = parser.parse_args()

    df = load_data(args.input)
    x, y, labels_true = extract_xy_and_labels(df)

    features = rolling_std_feature(pd.Series(y), window=args.window)
    model = fit_hmm(features, random_state=args.random_state)
    states = decode_states(model, features)

    segments = compute_segments(x, states)
    # print_segments(segments)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path("outputs") / "hmm" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    segments_path = out_dir / "segments.csv"
    labels_path = out_dir / "labels.csv"
    plot_path = out_dir / "hmm_states.png"

    segments_df = pd.DataFrame(
        [
            {
                "state": s.state,
                "start_idx": s.start_idx,
                "end_idx": s.end_idx,
                "start_x": s.start_x,
                "end_x": s.end_x,
                "length": s.length,
            }
            for s in segments
        ]
    )
    segments_df.to_csv(segments_path, index=False)

    labels_df = pd.DataFrame({"x": x, "y": y, "state": states})
    if labels_true is not None and len(labels_true) == len(states):
        labels_df["label_true"] = labels_true
    labels_df.to_csv(labels_path, index=False)

    if labels_true is not None and len(labels_true) == len(states):
        acc_direct = float(np.mean(states == labels_true))
        acc_flipped = float(np.mean((1 - states) == labels_true))
        if acc_flipped > acc_direct:
            accuracy = acc_flipped
            mapping = "flipped (state 0->1, state 1->0)"
        else:
            accuracy = acc_direct
            mapping = "direct (state 0->0, state 1->1)"
        print(f"Accuracy vs manual labels: {accuracy:.4f} ({mapping})")

    plot_results(x, y, states, output_path=plot_path)


if __name__ == "__main__":
    main()
