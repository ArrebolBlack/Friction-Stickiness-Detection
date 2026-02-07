from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import uniform_filter1d


@dataclass(frozen=True)
class EventDetectionResult:
    """Event detection outputs (1D)."""
    mask: np.ndarray      # (T,) bool
    envelope: np.ndarray  # (T,) float
    baseline: np.ndarray  # (T,) float
    highpass: np.ndarray  # (T,) float
    thr_hi: np.ndarray    # (T,) float
    thr_lo: np.ndarray    # (T,) float


def _interp_nans_1d(x: np.ndarray) -> np.ndarray:
    """Fill NaNs/inf by linear interpolation (edge-filled)."""
    x = np.asarray(x, dtype=float).ravel()
    idx = np.arange(x.size)
    valid = np.isfinite(x)
    if not np.any(valid):
        raise ValueError("Input signal has no finite values.")
    if np.all(valid):
        return x
    x_filled = x.copy()
    x_filled[~valid] = np.interp(idx[~valid], idx[valid], x[valid])
    return x_filled


def _rolling_mean(x: np.ndarray, win: int) -> np.ndarray:
    """Fast rolling mean via uniform_filter1d."""
    if win <= 1:
        return x.astype(float, copy=False)
    return uniform_filter1d(x.astype(float, copy=False), size=int(win), mode="nearest")


def _rolling_mad_sigma_approx(x: np.ndarray, win: int) -> np.ndarray:
    """
    Approx rolling robust scale (sigma) using:
        sigma ~ 1.4826 * E[|x - med|]
    Here we approximate rolling median with rolling mean for speed.
    """
    if win <= 1:
        med = np.median(x)
        mad = np.median(np.abs(x - med)) + 1e-12
        return np.full_like(x, 1.4826 * mad, dtype=float)

    mu = _rolling_mean(x, win)
    dev = np.abs(x - mu)
    return 1.4826 * _rolling_mean(dev, win) + 1e-12


def _fill_small_gaps(mask: np.ndarray, gap_len: int) -> np.ndarray:
    """Fill 0-gaps inside 1-runs if gap length <= gap_len."""
    if gap_len <= 0:
        return mask

    m = mask.astype(np.uint8, copy=True)
    n = m.size
    i = 0
    while i < n:
        if m[i] == 0:
            j = i
            while j < n and m[j] == 0:
                j += 1
            if i > 0 and j < n and (j - i) <= gap_len:
                m[i:j] = 1
            i = j
        else:
            i += 1
    return m.astype(bool)


def _remove_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Remove 1-runs shorter than min_len."""
    if min_len <= 1:
        return mask

    m = mask.astype(np.uint8, copy=True)
    n = m.size
    i = 0
    while i < n:
        if m[i] == 1:
            j = i
            while j < n and m[j] == 1:
                j += 1
            if (j - i) < min_len:
                m[i:j] = 0
            i = j
        else:
            i += 1
    return m.astype(bool)


def mask_to_segments(mask: np.ndarray) -> np.ndarray:
    """
    Convert boolean mask to [start, end) segments.
    Returns: (M, 2) int array
    """
    m = np.asarray(mask, dtype=bool).ravel()
    if m.size == 0:
        return np.zeros((0, 2), dtype=int)

    d = np.diff(m.astype(np.int8))
    starts = np.where(d == 1)[0] + 1
    ends = np.where(d == -1)[0] + 1
    if m[0]:
        starts = np.r_[0, starts]
    if m[-1]:
        ends = np.r_[ends, m.size]
    return np.vstack([starts, ends]).T.astype(int)


def detect_events(
    x: np.ndarray,
    *,
    baseline_win: int = 400,
    envelope_win: int = 15,
    threshold_win: int = 400,
    k_hi: float = 5.0,
    k_lo: float = 3.0,
    min_len: int = 10,
    gap_len: int = 8,
    ignore_prefix: int = 100,
) -> EventDetectionResult:
    """
    Strategy B:
      - Drop first `ignore_prefix` points completely (they won't affect baseline/envelope/threshold).
      - Run the entire detection pipeline on the tail.
      - Pad outputs back to full length (prefix mask=False; arrays filled for stable visualization).

    Notes:
      - This avoids early transient contaminating thresholds.
      - Filtering near the cut point uses 'nearest' within the tail only (minor boundary effect).
    """
    x_full = _interp_nans_1d(x)
    n = x_full.size

    if baseline_win < 1 or envelope_win < 1 or threshold_win < 1:
        raise ValueError("Window sizes must be >= 1.")
    if min_len < 1:
        raise ValueError("min_len must be >= 1.")
    if gap_len < 0:
        raise ValueError("gap_len must be >= 0.")
    if k_lo > k_hi:
        raise ValueError("Require k_lo <= k_hi for hysteresis stability.")
    if ignore_prefix < 0:
        raise ValueError("ignore_prefix must be >= 0.")

    baseline_win = int(baseline_win)
    envelope_win = int(envelope_win)
    threshold_win = int(threshold_win)
    ignore_prefix = int(min(ignore_prefix, n))  # clamp

    if ignore_prefix >= n:
        zeros = np.zeros(n, dtype=float)
        return EventDetectionResult(
            mask=np.zeros(n, dtype=bool),
            envelope=zeros.copy(),
            baseline=x_full.copy(),
            highpass=zeros.copy(),
            thr_hi=np.full(n, np.inf, dtype=float),
            thr_lo=np.full(n, np.inf, dtype=float),
        )

    # Tail-only pipeline
    x_tail = x_full[ignore_prefix:]
    nt = x_tail.size

    baseline_t = _rolling_mean(x_tail, baseline_win)
    highpass_t = x_tail - baseline_t
    envelope_t = _rolling_mean(np.abs(highpass_t), envelope_win)

    mu_t = _rolling_mean(envelope_t, threshold_win)
    sig_t = _rolling_mad_sigma_approx(envelope_t, threshold_win)

    thr_hi_t = mu_t + float(k_hi) * sig_t
    thr_lo_t = mu_t + float(k_lo) * sig_t

    # Hysteresis on tail
    mask_u8_t = np.zeros(nt, dtype=np.uint8)
    state = 0
    for i in range(nt):
        if state == 0:
            if envelope_t[i] > thr_hi_t[i]:
                state = 1
        else:
            if envelope_t[i] < thr_lo_t[i]:
                state = 0
        mask_u8_t[i] = state
    mask_t = mask_u8_t.astype(bool)

    # Postprocess on tail
    mask_t = _fill_small_gaps(mask_t, gap_len=int(gap_len))
    mask_t = _remove_short_runs(mask_t, min_len=int(min_len))

    # Pad back to full length
    mask = np.zeros(n, dtype=bool)
    mask[ignore_prefix:] = mask_t

    baseline = x_full.copy()
    baseline[ignore_prefix:] = baseline_t

    highpass = np.zeros(n, dtype=float)
    highpass[ignore_prefix:] = highpass_t

    envelope = np.zeros(n, dtype=float)
    envelope[ignore_prefix:] = envelope_t

    thr_hi = np.full(n, np.inf, dtype=float)
    thr_lo = np.full(n, np.inf, dtype=float)
    thr_hi[ignore_prefix:] = thr_hi_t
    thr_lo[ignore_prefix:] = thr_lo_t

    return EventDetectionResult(
        mask=mask,
        envelope=envelope,
        baseline=baseline,
        highpass=highpass,
        thr_hi=thr_hi,
        thr_lo=thr_lo,
    )
