import numpy as np
from scipy.ndimage import uniform_filter1d

def mad(x):
    m = np.median(x)
    return np.median(np.abs(x - m)) + 1e-12

def rolling_median_approx(x, win):
    # 用均值滤波近似滚动统计（快），如果你想更鲁棒可换成 rolling median 实现
    return uniform_filter1d(x, size=win, mode="nearest")

def rolling_mad_approx(x, win):
    # 近似：先做 |x-med| 再平滑
    med = rolling_median_approx(x, win)
    dev = np.abs(x - med)
    return 1.4826 * uniform_filter1d(dev, size=win, mode="nearest") + 1e-12

def fill_small_gaps(mask, gap_len):
    if gap_len <= 0: 
        return mask
    mask = mask.astype(np.uint8)
    n = len(mask)
    i = 0
    while i < n:
        if mask[i] == 0:
            j = i
            while j < n and mask[j] == 0:
                j += 1
            if i > 0 and j < n and (j - i) <= gap_len:
                mask[i:j] = 1
            i = j
        else:
            i += 1
    return mask.astype(bool)

def remove_short_runs(mask, min_len):
    if min_len <= 1:
        return mask
    mask = mask.astype(np.uint8)
    n = len(mask)
    i = 0
    while i < n:
        if mask[i] == 1:
            j = i
            while j < n and mask[j] == 1:
                j += 1
            if (j - i) < min_len:
                mask[i:j] = 0
            i = j
        else:
            i += 1
    return mask.astype(bool)

def detect_events_01(x,
                     baseline_win=400,   # 大窗口：去基线
                     env_win=15,         # 小窗口：包络平滑
                     thr_win=400,        # 阈值自适应窗口（可和baseline_win同量级）
                     k_hi=5.0,
                     k_lo=3.0,
                     min_len=10,
                     gap_len=8):
    x = np.asarray(x, float)

    # A) 去基线（等价高通）
    baseline = uniform_filter1d(x, size=baseline_win, mode="nearest")
    x_hp = x - baseline

    # B) 能量/包络
    env = uniform_filter1d(np.abs(x_hp), size=env_win, mode="nearest")

    # C) 自适应阈值（滚动 median + MAD）
    med = rolling_median_approx(env, thr_win)
    sig = rolling_mad_approx(env, thr_win)
    thr_hi = med + k_hi * sig
    thr_lo = med + k_lo * sig

    # D) 滞回判定
    y = np.zeros_like(env, dtype=np.uint8)
    state = 0
    for i in range(len(env)):
        if state == 0:
            if env[i] > thr_hi[i]:
                state = 1
        else:
            if env[i] < thr_lo[i]:
                state = 0
        y[i] = state

    mask = y.astype(bool)

    # E) 段后处理：补洞 + 去短段
    mask = fill_small_gaps(mask, gap_len=gap_len)
    mask = remove_short_runs(mask, min_len=min_len)

    return mask, env, baseline
