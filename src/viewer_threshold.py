import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RangeSlider, Button

# >>> ADD: export utils
from export_utils import make_run_dir, export_row_xlsx, save_params_snapshot, print_export_done


# =========================
# Config: 修改这里
# =========================
XLSX_PATH = "data/abstract.xlsx"
SHEET_NAME = 0
DROP_NON_NUMERIC = True

INIT_ROW = 0
INIT_WINDOW = 300  # None 表示全显示

# --- Gaussian smoothing (图2 & 检测输入) ---
SIGMA_INIT = 2.0
SIGMA_MIN = 0.0
SIGMA_MAX = 20.0
SIGMA_STEP = 0.1

# --- Threshold-curve detector defaults (基于 Gaussian 后数据 y_sm) ---
IGNORE_PREFIX_INIT = 100  # 忽略前缀（噪声区）
MIN_LEN_INIT = 10         # 最短事件长度（1-run）
GAP_LEN_INIT = 8          # 补小空洞长度（0-gap）

THR_GRID_N = 400          # 阈值曲线采样点数
INIT_KEEP_RATIO = 0.05    # 初始阈值：保留 top keep_ratio 点（post-ignore 区域）

AUTO_SLOPE_Q = 0.15
AUTO_MIN_PLATEAU = 15
# =========================

# >>> ADD: export config
OUTPUT_ROOT = "output"
ALGO_NAME = "viewer_threshold_curve"


def load_xlsx_as_row_timeseries(path: str, sheet_name=0, drop_non_numeric=True):
    df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    if drop_non_numeric:
        df_num = df.apply(pd.to_numeric, errors="coerce")
        df_num = df_num.dropna(axis=1, how="all")
    else:
        df_num = df
    df_num = df_num.dropna(axis=0, how="all")
    data = df_num.to_numpy(dtype=float)  # shape = (N, T)
    return data, df_num


def gaussian_kernel1d(sigma: float, radius=None) -> np.ndarray:
    if sigma is None or sigma <= 0:
        return np.array([1.0], dtype=float)
    if radius is None:
        radius = int(np.ceil(3 * sigma))
    radius = int(max(0, radius))
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= np.sum(k)
    return k


def gaussian_smooth_nan(y: np.ndarray, sigma: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if sigma is None or sigma <= 0:
        return y.copy()
    k = gaussian_kernel1d(sigma, radius=None)
    valid = np.isfinite(y)
    y0 = np.where(valid, y, 0.0)
    w = valid.astype(float)
    ys = np.convolve(y0, k, mode="same")
    ws = np.convolve(w, k, mode="same")
    out = np.where(ws > 1e-12, ys / ws, np.nan)
    return out


def interp_nan_1d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    n = y.size
    idx = np.arange(n)
    valid = np.isfinite(y)
    if not np.any(valid):
        return np.zeros_like(y)
    if np.all(valid):
        return y
    y_f = y.copy()
    y_f[~valid] = np.interp(idx[~valid], idx[valid], y[valid])
    return y_f


def fill_small_gaps(mask: np.ndarray, gap_len: int) -> np.ndarray:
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


def remove_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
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


def event_ratio(mask: np.ndarray) -> float:
    return float(np.mean(mask.astype(np.float32))) if mask.size else 0.0


def draw_event_band(ax, x, mask, *, alpha=0.35):
    return ax.fill_between(
        x, 0.0, 1.0,
        where=mask,
        step="pre",
        transform=ax.get_xaxis_transform(),
        alpha=alpha,
        linewidth=0,
    )


def draw_ignore_region(ax, ignore_prefix: int, *, alpha=0.12):
    if ignore_prefix <= 0:
        return None
    return ax.axvspan(0, ignore_prefix, alpha=alpha, linewidth=0)


def set_no_event_text(ax, old_text, mask):
    if old_text is not None:
        try:
            old_text.remove()
        except Exception:
            pass
        old_text = None
    if not np.any(mask):
        old_text = ax.text(
            0.02, 0.92,
            "No events detected (mask all zeros)",
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
        )
    return old_text


def curve_and_detect_on_ysm(
    y_sm: np.ndarray,
    *,
    ignore_prefix: int,
    thr: float,
    min_len: int,
    gap_len: int,
    grid_n: int,
):
    y_sm = np.asarray(y_sm, dtype=float)
    T = y_sm.size
    ignore_prefix = int(np.clip(ignore_prefix, 0, max(0, T - 1)))
    min_len = int(max(1, min_len))
    gap_len = int(max(0, gap_len))
    grid_n = int(max(50, grid_n))

    y_f = interp_nan_1d(y_sm)

    post = y_f[ignore_prefix:]
    post = post[np.isfinite(post)]
    if post.size == 0:
        lo, hi = 0.0, 1.0
        thr_grid = np.linspace(lo, hi, grid_n)
        coverage = np.zeros_like(thr_grid)
        mask = np.zeros(T, dtype=bool)
        segments = np.zeros((0, 2), dtype=int)
        thr_used = float(thr)
        return y_f, thr_grid, coverage, mask, segments, thr_used, lo, hi

    lo = float(np.quantile(post, 0.001))
    hi = float(np.quantile(post, 0.999))
    lo = min(lo, float(np.min(post)))
    hi = max(hi, float(np.max(post)))
    if hi - lo < 1e-12:
        hi = lo + 1e-9

    thr_grid = np.linspace(lo, hi, grid_n)

    post_sorted = np.sort(post)
    n = post_sorted.size
    idxs = np.searchsorted(post_sorted, thr_grid, side="right")
    remaining = (n - idxs).astype(float)
    coverage = 100.0 * (remaining / n)

    thr_used = float(np.clip(thr, lo, hi))

    mask = (y_f > thr_used)
    if ignore_prefix > 0:
        mask[:ignore_prefix] = False

    mask = fill_small_gaps(mask, gap_len=gap_len)
    mask = remove_short_runs(mask, min_len=min_len)
    segments = mask_to_segments(mask)

    return y_f, thr_grid, coverage, mask, segments, thr_used, lo, hi


def suggest_thr_from_keep_ratio_on_ysm(y_f: np.ndarray, ignore_prefix: int, keep_ratio: float):
    y_f = np.asarray(y_f, dtype=float)
    T = y_f.size
    ignore_prefix = int(np.clip(ignore_prefix, 0, max(0, T - 1)))
    post = y_f[ignore_prefix:]
    post = post[np.isfinite(post)]
    if post.size == 0:
        return 0.0
    keep_ratio = float(np.clip(keep_ratio, 1e-6, 0.999999))
    return float(np.quantile(post, 1.0 - keep_ratio))


def auto_pick_threshold(thr_grid: np.ndarray, coverage: np.ndarray):
    tg = np.asarray(thr_grid, dtype=float)
    cv = np.asarray(coverage, dtype=float)
    if tg.size < 5 or cv.size != tg.size:
        return float(tg[tg.size // 2]) if tg.size else 0.0

    dcv = np.diff(cv)
    dt = np.diff(tg) + 1e-12
    slope = np.abs(dcv / dt)
    slope_full = np.r_[slope[0], slope]

    thr_s = float(np.quantile(slope_full, AUTO_SLOPE_Q))
    cand = slope_full <= thr_s

    best = None  # (len, i, j)
    i = 0
    n = cand.size
    while i < n:
        if cand[i]:
            j = i + 1
            while j < n and cand[j]:
                j += 1
            run_len = j - i
            if run_len >= AUTO_MIN_PLATEAU:
                if best is None or run_len > best[0]:
                    best = (run_len, i, j)
            i = j
        else:
            i += 1

    if best is None:
        k = int(np.argmin(slope_full))
        return float(tg[k])

    _, i, j = best
    k = (i + j) // 2
    return float(tg[k])


# >>> ADD: fast detector for export (avoid computing full curve per row)
def detect_mask_on_ysm_fast(y_sm: np.ndarray, *, ignore_prefix: int, thr: float, min_len: int, gap_len: int):
    y_f = interp_nan_1d(y_sm)
    T = y_f.size
    ignore_prefix = int(np.clip(ignore_prefix, 0, max(0, T - 1)))

    post = y_f[ignore_prefix:]
    post = post[np.isfinite(post)]
    if post.size > 0:
        lo = float(np.quantile(post, 0.001))
        hi = float(np.quantile(post, 0.999))
        lo = min(lo, float(np.min(post)))
        hi = max(hi, float(np.max(post)))
        if hi - lo < 1e-12:
            hi = lo + 1e-9
        thr_used = float(np.clip(thr, lo, hi))
    else:
        lo, hi = 0.0, 1.0
        thr_used = float(thr)

    mask = (y_f > thr_used)
    if ignore_prefix > 0:
        mask[:ignore_prefix] = False
    mask = fill_small_gaps(mask, gap_len=int(max(0, gap_len)))
    mask = remove_short_runs(mask, min_len=int(max(1, min_len)))
    return y_f, mask, thr_used, lo, hi


def main():
    data, _ = load_xlsx_as_row_timeseries(
        XLSX_PATH, sheet_name=SHEET_NAME, drop_non_numeric=DROP_NON_NUMERIC
    )
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"数据维度异常：{data.shape}。请确认 xlsx 中每行是一条时间序列、且有数值列。")

    n_rows, T = data.shape
    row_idx0 = int(np.clip(INIT_ROW, 0, n_rows - 1))
    x = np.arange(T)

    if INIT_WINDOW is None or INIT_WINDOW >= T:
        xmin0, xmax0 = 0, T - 1
    else:
        xmin0, xmax0 = 0, min(T - 1, INIT_WINDOW - 1)

    sigma0 = float(np.clip(SIGMA_INIT, SIGMA_MIN, SIGMA_MAX))
    ignore_prefix0 = int(np.clip(IGNORE_PREFIX_INIT, 0, T - 1))
    min_len0 = int(np.clip(MIN_LEN_INIT, 1, T))
    gap_len0 = int(np.clip(GAP_LEN_INIT, 0, T))

    y_raw0 = data[row_idx0]
    y_sm0 = gaussian_smooth_nan(y_raw0, sigma0)
    y_sm0_f = interp_nan_1d(y_sm0)
    thr0 = suggest_thr_from_keep_ratio_on_ysm(y_sm0_f, ignore_prefix0, INIT_KEEP_RATIO)

    y_f0, thr_grid0, cov0, mask0, seg0, thr0, lo0, hi0 = curve_and_detect_on_ysm(
        y_sm0,
        ignore_prefix=ignore_prefix0,
        thr=thr0,
        min_len=min_len0,
        gap_len=gap_len0,
        grid_n=THR_GRID_N,
    )
    thr_auto0 = auto_pick_threshold(thr_grid0, cov0)

    plt.rcParams["figure.figsize"] = (12, 14)
    fig = plt.figure()
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1], hspace=0.42)
    ax_raw = fig.add_subplot(gs[0, 0])
    ax_smooth = fig.add_subplot(gs[1, 0], sharex=ax_raw)
    ax_curve = fig.add_subplot(gs[2, 0])
    ax_det = fig.add_subplot(gs[3, 0], sharex=ax_raw)

    plt.subplots_adjust(bottom=0.46)

    (line_raw,) = ax_raw.plot(x, y_raw0, lw=1.0)
    ax_raw.set_title(f"Raw | Row {row_idx0}/{n_rows-1} (T={T})")
    ax_raw.set_ylabel("value")
    ax_raw.set_xlim(xmin0, xmax0)
    ax_raw.grid(True, alpha=0.18)

    (line_smooth,) = ax_smooth.plot(x, y_sm0, lw=1.0)
    ax_smooth.set_title(f"Gaussian smoothed (used for detection) | sigma={sigma0:.2f}")
    ax_smooth.set_ylabel("value")
    ax_smooth.grid(True, alpha=0.18)

    (line_curve,) = ax_curve.plot(thr_grid0, cov0, lw=1.6)
    ax_curve.set_title("Threshold curve on y_sm (post-ignore): coverage(%) vs threshold t (keep y_sm > t)")
    ax_curve.set_xlabel("threshold t (in y_sm units)")
    ax_curve.set_ylabel("coverage (%)")
    ax_curve.grid(True, alpha=0.22)

    vline_thr = ax_curve.axvline(thr0, linestyle="--", linewidth=1.2)
    vline_auto = ax_curve.axvline(thr_auto0, linestyle="-.", linewidth=1.4)

    (line_det,) = ax_det.plot(x, y_f0, lw=1.0, label="y_sm (Gaussian output)")
    (line_thr_h,) = ax_det.plot(x, np.full(T, thr0), lw=1.0, label="threshold t (manual)")
    ax_det.set_title(
        f"Detect on y_sm: mask = (y_sm > t) | segments={len(seg0)} | coverage={event_ratio(mask0)*100:.1f}% | "
        f"thr={thr0:.4g} (auto={thr_auto0:.4g}), min_len={min_len0}, gap={gap_len0}, ign={ignore_prefix0}"
    )
    ax_det.set_xlabel("distance index")
    ax_det.set_ylabel("y_sm")
    ax_det.grid(True, alpha=0.22)
    ax_det.legend(loc="upper right")

    band_raw = draw_event_band(ax_raw, x, mask0, alpha=0.35)
    band_smooth = draw_event_band(ax_smooth, x, mask0, alpha=0.35)
    band_det = draw_event_band(ax_det, x, mask0, alpha=0.28)

    no_text_raw = set_no_event_text(ax_raw, None, mask0)
    no_text_smooth = set_no_event_text(ax_smooth, None, mask0)
    no_text_det = set_no_event_text(ax_det, None, mask0)

    ign_patch_raw = draw_ignore_region(ax_raw, ignore_prefix0, alpha=0.12)
    ign_patch_smooth = draw_ignore_region(ax_smooth, ignore_prefix0, alpha=0.12)
    ign_patch_det = draw_ignore_region(ax_det, ignore_prefix0, alpha=0.10)

    shade_raw, shade_smooth, shade_det = [], [], []

    def clear_shades():
        nonlocal shade_raw, shade_smooth, shade_det
        for p in shade_raw + shade_smooth + shade_det:
            try:
                p.remove()
            except Exception:
                pass
        shade_raw, shade_smooth, shade_det = [], [], []

    def add_shades(segments):
        nonlocal shade_raw, shade_smooth, shade_det
        for s, e in segments:
            shade_raw.append(ax_raw.axvspan(s, e, alpha=0.18, edgecolor="k", linewidth=0.6))
            shade_smooth.append(ax_smooth.axvspan(s, e, alpha=0.18, edgecolor="k", linewidth=0.6))
            shade_det.append(ax_det.axvspan(s, e, alpha=0.10, edgecolor="k", linewidth=0.6))

    add_shades(seg0)

    def autoset_ylim_pair(ax1, ax2, y1, y2):
        v1 = y1[np.isfinite(y1)]
        v2 = y2[np.isfinite(y2)]
        vals = np.concatenate([v1, v2]) if (v1.size + v2.size) > 0 else np.array([])
        if vals.size > 0:
            pad = 0.05 * (np.nanmax(vals) - np.nanmin(vals) + 1e-9)
            ylo, yhi = np.nanmin(vals) - pad, np.nanmax(vals) + pad
            ax1.set_ylim(ylo, yhi)
            ax2.set_ylim(ylo, yhi)

    def autoset_ylim_det(ax, y):
        v = y[np.isfinite(y)]
        if v.size > 0:
            pad = 0.08 * (np.nanmax(v) - np.nanmin(v) + 1e-9)
            ax.set_ylim(np.nanmin(v) - pad, np.nanmax(v) + pad)

    autoset_ylim_pair(ax_raw, ax_smooth, y_raw0, y_sm0)
    autoset_ylim_det(ax_det, y_f0)

    # =========================
    # Sliders & Buttons
    # =========================
    ax_row = plt.axes([0.12, 0.40, 0.76, 0.025])
    s_row = Slider(ax=ax_row, label="row", valmin=0, valmax=n_rows - 1, valinit=row_idx0, valstep=1)

    ax_rng = plt.axes([0.12, 0.365, 0.76, 0.025])
    s_rng = RangeSlider(ax=ax_rng, label="x-window", valmin=0, valmax=T - 1, valinit=(xmin0, xmax0), valstep=1)

    ax_sig = plt.axes([0.12, 0.33, 0.76, 0.025])
    s_sig = Slider(ax=ax_sig, label="sigma (Gaussian)", valmin=SIGMA_MIN, valmax=SIGMA_MAX, valinit=sigma0, valstep=SIGMA_STEP)

    ax_ign = plt.axes([0.12, 0.295, 0.76, 0.02])
    s_ign = Slider(ax=ax_ign, label="ignore_prefix", valmin=0, valmax=min(T - 1, 5000), valinit=ignore_prefix0, valstep=1)

    ax_thr = plt.axes([0.12, 0.26, 0.76, 0.02])
    s_thr = Slider(
        ax=ax_thr,
        label="threshold t (compare on y_sm)",
        valmin=lo0,
        valmax=hi0,
        valinit=thr0,
        valstep=(hi0 - lo0) / 500.0
    )

    ax_minlen = plt.axes([0.12, 0.225, 0.76, 0.02])
    s_minlen = Slider(ax=ax_minlen, label="min_len", valmin=1, valmax=min(T, 1000), valinit=min_len0, valstep=1)

    ax_gap = plt.axes([0.12, 0.19, 0.76, 0.02])
    s_gap = Slider(ax=ax_gap, label="gap_len", valmin=0, valmax=min(T, 1000), valinit=gap_len0, valstep=1)

    # Buttons (right column): keep your required 3 buttons + keep Auto thr
    ax_btn_reset = plt.axes([0.92, 0.05, 0.05, 0.04])
    btn_reset = Button(ax_btn_reset, "Reset")

    ax_btn_export_cur = plt.axes([0.92, 0.14, 0.05, 0.04])
    btn_export_cur = Button(ax_btn_export_cur, "Export\ncurrent")

    ax_btn_export_all = plt.axes([0.92, 0.23, 0.05, 0.04])
    btn_export_all = Button(ax_btn_export_all, "Export\nall")

    ax_btn_auto = plt.axes([0.92, 0.32, 0.05, 0.04])
    btn_auto = Button(ax_btn_auto, "Auto\nthr")

    in_update = {"flag": False}
    auto_thr_state = {"val": float(thr_auto0)}

    def _collect_params() -> dict:
        xmin, xmax = s_rng.val
        return {
            "row": int(s_row.val),
            "x_window": [int(xmin), int(xmax)],
            "sigma": float(s_sig.val),
            "ignore_prefix": int(s_ign.val),
            "thr": float(s_thr.val),
            "min_len": int(s_minlen.val),
            "gap_len": int(s_gap.val),
            "thr_grid_n": int(THR_GRID_N),
            "thr_clip_policy": "clip_to_row_[q0.001,q0.999]_range",
            "init_keep_ratio": float(INIT_KEEP_RATIO),
            "auto_slope_q": float(AUTO_SLOPE_Q),
            "auto_min_plateau": int(AUTO_MIN_PLATEAU),
        }

    def update_thr_slider_range(new_lo, new_hi, keep_current=True):
        new_lo = float(new_lo)
        new_hi = float(new_hi)
        if new_hi - new_lo < 1e-12:
            new_hi = new_lo + 1e-9
        cur = float(s_thr.val)
        if keep_current:
            cur = float(np.clip(cur, new_lo, new_hi))
        else:
            cur = float(np.clip(cur, new_lo, new_hi))

        s_thr.valmin = new_lo
        s_thr.valmax = new_hi
        s_thr.ax.set_xlim(new_lo, new_hi)
        s_thr.valstep = (new_hi - new_lo) / 500.0
        s_thr.set_val(cur)

    def update_plot(_=None):
        nonlocal band_raw, band_smooth, band_det
        nonlocal no_text_raw, no_text_smooth, no_text_det
        nonlocal ign_patch_raw, ign_patch_smooth, ign_patch_det

        if in_update["flag"]:
            return
        in_update["flag"] = True
        try:
            ridx = int(s_row.val)
            sigma = float(s_sig.val)
            ignore_prefix = int(s_ign.val)
            min_len = int(s_minlen.val)
            gap_len = int(s_gap.val)
            thr = float(s_thr.val)

            y_raw = data[ridx]
            y_sm = gaussian_smooth_nan(y_raw, sigma)

            y_f, thr_grid, cov, mask, segments, thr_used, lo, hi = curve_and_detect_on_ysm(
                y_sm,
                ignore_prefix=ignore_prefix,
                thr=thr,
                min_len=min_len,
                gap_len=gap_len,
                grid_n=THR_GRID_N,
            )
            thr_auto = auto_pick_threshold(thr_grid, cov)
            auto_thr_state["val"] = float(thr_auto)

            if (abs(lo - s_thr.valmin) / (abs(s_thr.valmin) + 1e-9) > 0.2) or (
                abs(hi - s_thr.valmax) / (abs(s_thr.valmax) + 1e-9) > 0.2
            ):
                update_thr_slider_range(lo, hi, keep_current=True)

            line_raw.set_ydata(y_raw)
            line_smooth.set_ydata(y_sm)

            line_curve.set_xdata(thr_grid)
            line_curve.set_ydata(cov)
            ax_curve.relim()
            ax_curve.autoscale_view()

            vline_thr.set_xdata([thr_used, thr_used])
            vline_auto.set_xdata([thr_auto, thr_auto])

            line_det.set_ydata(y_f)
            line_thr_h.set_ydata(np.full_like(y_f, thr_used, dtype=float))

            for b in (band_raw, band_smooth, band_det):
                try:
                    b.remove()
                except Exception:
                    pass
            band_raw = draw_event_band(ax_raw, x, mask, alpha=0.35)
            band_smooth = draw_event_band(ax_smooth, x, mask, alpha=0.35)
            band_det = draw_event_band(ax_det, x, mask, alpha=0.28)

            no_text_raw = set_no_event_text(ax_raw, no_text_raw, mask)
            no_text_smooth = set_no_event_text(ax_smooth, no_text_smooth, mask)
            no_text_det = set_no_event_text(ax_det, no_text_det, mask)

            for p in (ign_patch_raw, ign_patch_smooth, ign_patch_det):
                if p is not None:
                    try:
                        p.remove()
                    except Exception:
                        pass
            ign_patch_raw = draw_ignore_region(ax_raw, ignore_prefix, alpha=0.12)
            ign_patch_smooth = draw_ignore_region(ax_smooth, ignore_prefix, alpha=0.12)
            ign_patch_det = draw_ignore_region(ax_det, ignore_prefix, alpha=0.10)

            ax_raw.set_title(f"Raw | Row {ridx}/{n_rows-1} (T={T})")
            ax_smooth.set_title(f"Gaussian smoothed (used for detection) | sigma={sigma:.2f}")
            ax_det.set_title(
                f"Detect on y_sm: mask=(y_sm>t) | segments={len(segments)} | coverage={event_ratio(mask)*100:.1f}% | "
                f"thr={thr_used:.4g} (auto={thr_auto:.4g}), min_len={min_len}, gap={gap_len}, ign={ignore_prefix}"
            )

            xmin, xmax = s_rng.val
            ax_raw.set_xlim(xmin, xmax)
            ax_smooth.set_xlim(xmin, xmax)
            ax_det.set_xlim(xmin, xmax)

            clear_shades()
            add_shades(segments)

            autoset_ylim_pair(ax_raw, ax_smooth, y_raw, y_sm)
            autoset_ylim_det(ax_det, y_f)

            fig.canvas.draw_idle()
        finally:
            in_update["flag"] = False

    def on_reset(_event):
        s_row.set_val(row_idx0)
        s_rng.set_val((xmin0, xmax0))
        s_sig.set_val(sigma0)
        s_ign.set_val(ignore_prefix0)
        s_minlen.set_val(min_len0)
        s_gap.set_val(gap_len0)

        y_raw = data[row_idx0]
        y_sm = gaussian_smooth_nan(y_raw, sigma0)
        y_f = interp_nan_1d(y_sm)
        thr = suggest_thr_from_keep_ratio_on_ysm(y_f, ignore_prefix0, INIT_KEEP_RATIO)

        y_f, thr_grid, cov, mask, segments, thr_used, lo, hi = curve_and_detect_on_ysm(
            y_sm,
            ignore_prefix=ignore_prefix0,
            thr=thr,
            min_len=min_len0,
            gap_len=gap_len0,
            grid_n=THR_GRID_N,
        )
        thr_auto = auto_pick_threshold(thr_grid, cov)
        auto_thr_state["val"] = float(thr_auto)

        update_thr_slider_range(lo, hi, keep_current=False)
        s_thr.set_val(float(np.clip(thr_used, s_thr.valmin, s_thr.valmax)))

    def on_auto_threshold(_event):
        s_thr.set_val(float(auto_thr_state["val"]))

    # >>> ADD: export callbacks
    def on_export_current(_event):
        params = _collect_params()
        ridx = int(params["row"])

        run_dir = make_run_dir(OUTPUT_ROOT, ALGO_NAME)
        dataset_info = {
            "xlsx_path": XLSX_PATH,
            "sheet_name": SHEET_NAME,
            "drop_non_numeric": DROP_NON_NUMERIC,
            "n_rows": int(n_rows),
            "T": int(T),
        }
        save_params_snapshot(
            run_dir,
            algo_name=ALGO_NAME,
            params=params,
            dataset_info=dataset_info,
            extra_meta={"mode": "current", "row_idx": ridx, "row_id": ridx + 1},
        )

        y_raw = data[ridx]
        y_sm = gaussian_smooth_nan(y_raw, params["sigma"])
        _, mask, thr_used, lo, hi = detect_mask_on_ysm_fast(
            y_sm,
            ignore_prefix=params["ignore_prefix"],
            thr=params["thr"],
            min_len=params["min_len"],
            gap_len=params["gap_len"],
        )
        export_row_xlsx(run_dir, row_idx=ridx, raw=y_raw, label=mask.astype(np.uint8), prefix="curve", one_based=True)
        print_export_done(run_dir, n_files=1)

    def on_export_all(_event):
        params = _collect_params()
        run_dir = make_run_dir(OUTPUT_ROOT, ALGO_NAME)

        dataset_info = {
            "xlsx_path": XLSX_PATH,
            "sheet_name": SHEET_NAME,
            "drop_non_numeric": DROP_NON_NUMERIC,
            "n_rows": int(n_rows),
            "T": int(T),
        }
        save_params_snapshot(
            run_dir,
            algo_name=ALGO_NAME,
            params=params,
            dataset_info=dataset_info,
            extra_meta={"mode": "all", "selected_row_at_export": int(params["row"])},
        )

        n_files = 0
        for ridx in range(n_rows):
            y_raw = data[ridx]
            y_sm = gaussian_smooth_nan(y_raw, params["sigma"])
            _, mask, thr_used, lo, hi = detect_mask_on_ysm_fast(
                y_sm,
                ignore_prefix=params["ignore_prefix"],
                thr=params["thr"],
                min_len=params["min_len"],
                gap_len=params["gap_len"],
            )
            export_row_xlsx(run_dir, row_idx=ridx, raw=y_raw, label=mask.astype(np.uint8), prefix="curve", one_based=True)
            n_files += 1

        print_export_done(run_dir, n_files=n_files)

    s_row.on_changed(update_plot)
    s_rng.on_changed(update_plot)
    s_sig.on_changed(update_plot)
    s_ign.on_changed(update_plot)
    s_thr.on_changed(update_plot)
    s_minlen.on_changed(update_plot)
    s_gap.on_changed(update_plot)

    btn_reset.on_clicked(on_reset)
    btn_auto.on_clicked(on_auto_threshold)
    btn_export_cur.on_clicked(on_export_current)
    btn_export_all.on_clicked(on_export_all)

    plt.show()


if __name__ == "__main__":
    main()
