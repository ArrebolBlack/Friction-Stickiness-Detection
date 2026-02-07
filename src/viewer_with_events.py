import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RangeSlider, Button

from event_detection import detect_events, mask_to_segments
from export_utils import make_run_dir, export_row_xlsx, save_params_snapshot, print_export_done


# =========================
# Config: 修改这里
# =========================
XLSX_PATH = "data/abstract.xlsx"
SHEET_NAME = 0
DROP_NON_NUMERIC = True

# --- Export ---
OUTPUT_ROOT = "output"
ALGO_NAME = "viewer_with_events"  # folder name: <timestamp>_<algo>
EXPORT_PREFIX = "curve"           # curve_1_data.xlsx, curve_2_data.xlsx, ...

INIT_ROW = 0
INIT_WINDOW = 300  # None 表示全显示

# --- Gaussian smoothing (仅用于“可视化”第二幅图) ---
SIGMA_INIT = 2.0
SIGMA_MIN = 0.0
SIGMA_MAX = 20.0
SIGMA_STEP = 0.1

# --- Event detection default params ---
BASELINE_WIN_INIT = 400
ENV_WIN_INIT = 15
THR_WIN_INIT = 400
K_HI_INIT = 5.0
K_LO_INIT = 3.0
MIN_LEN_INIT = 10
GAP_LEN_INIT = 8
IGNORE_PREFIX_INIT = 100
# =========================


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


def event_ratio(mask: np.ndarray) -> float:
    if mask.size == 0:
        return 0.0
    return float(np.mean(mask.astype(np.float32)))


def draw_event_band(ax, x, mask, *, alpha=0.35):
    """
    Draw a bottom-fixed band indicating event(mask==1).
    Uses axis transform so band always sticks to the bottom regardless of y-scale.
    """
    band = ax.fill_between(
        x,
        0.0, 1.0,
        where=mask,
        step="pre",
        transform=ax.get_xaxis_transform(),
        alpha=alpha,
        linewidth=0,
    )
    return band


def set_no_event_text(ax, old_text, mask):
    """
    If no events detected, show a visible text label.
    """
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


def main():
    data, _ = load_xlsx_as_row_timeseries(
        XLSX_PATH, sheet_name=SHEET_NAME, drop_non_numeric=DROP_NON_NUMERIC
    )
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"数据维度异常：{data.shape}。请确认 xlsx 中每行是一条时间序列、且有数值列。")

    n_rows, T = data.shape
    row_idx0 = int(np.clip(INIT_ROW, 0, n_rows - 1))
    x = np.arange(T)

    # 初始窗口
    if INIT_WINDOW is None or INIT_WINDOW >= T:
        xmin0, xmax0 = 0, T - 1
    else:
        xmin0, xmax0 = 0, min(T - 1, INIT_WINDOW - 1)

    # 初始 sigma（仅用于可视化）
    sigma0 = float(np.clip(SIGMA_INIT, SIGMA_MIN, SIGMA_MAX))

    # 初始事件检测参数
    baseline_win0 = int(np.clip(BASELINE_WIN_INIT, 1, T))
    env_win0 = int(np.clip(ENV_WIN_INIT, 1, T))
    thr_win0 = int(np.clip(THR_WIN_INIT, 1, T))
    k_hi0 = float(K_HI_INIT)
    k_lo0 = float(K_LO_INIT)
    min_len0 = int(np.clip(MIN_LEN_INIT, 1, T))
    gap_len0 = int(np.clip(GAP_LEN_INIT, 0, T))
    ignore_prefix0 = int(np.clip(IGNORE_PREFIX_INIT, 0, T - 1))

    # 初始数据
    y_raw0 = data[row_idx0]
    y_sm0 = gaussian_smooth_nan(y_raw0, sigma0)

    res0 = detect_events(
        y_raw0,
        baseline_win=baseline_win0,
        envelope_win=env_win0,
        threshold_win=thr_win0,
        k_hi=k_hi0,
        k_lo=k_lo0,
        min_len=min_len0,
        gap_len=gap_len0,
        ignore_prefix=ignore_prefix0,
    )
    seg0 = mask_to_segments(res0.mask)

    # Keep latest computed result for exporting without recomputing (best-effort).
    last_state = {
        "row_idx": row_idx0,
        "raw": y_raw0,
        "mask": res0.mask,
        "segments": seg0,
        "params": {
            "sigma_visual": sigma0,
            "baseline_win": baseline_win0,
            "envelope_win": env_win0,
            "threshold_win": thr_win0,
            "k_hi": k_hi0,
            "k_lo": k_lo0,
            "min_len": min_len0,
            "gap_len": gap_len0,
            "ignore_prefix": ignore_prefix0,
        },
    }

    # ============ Figure layout ============
    plt.rcParams["figure.figsize"] = (12, 11)
    fig, (ax_raw, ax_smooth, ax_evt) = plt.subplots(nrows=3, ncols=1, sharex=True)
    plt.subplots_adjust(bottom=0.44, hspace=0.18)

    # --- Raw plot ---
    (line_raw,) = ax_raw.plot(x, y_raw0, lw=1.0)
    ax_raw.set_title(f"Raw | Row {row_idx0}/{n_rows-1} (T={T})")
    ax_raw.set_ylabel("value")
    ax_raw.set_xlim(xmin0, xmax0)
    ax_raw.grid(True, alpha=0.18)

    # --- Smoothed plot (visual only) ---
    (line_smooth,) = ax_smooth.plot(x, y_sm0, lw=1.0)
    ax_smooth.set_title(f"Gaussian smoothed (visual) | sigma={sigma0:.2f}")
    ax_smooth.set_ylabel("value")
    ax_smooth.set_xlim(xmin0, xmax0)
    ax_smooth.grid(True, alpha=0.18)

    # --- Event plot: envelope + thresholds ---
    (line_env,) = ax_evt.plot(x, res0.envelope, lw=1.0, label="envelope")
    (line_thr_hi,) = ax_evt.plot(x, res0.thr_hi, lw=1.0, label="thr_hi")
    (line_thr_lo,) = ax_evt.plot(x, res0.thr_lo, lw=1.0, label="thr_lo")
    ax_evt.set_xlabel("distance index")
    ax_evt.set_ylabel("envelope / threshold")
    ax_evt.set_xlim(xmin0, xmax0)
    ax_evt.grid(True, alpha=0.22)
    ax_evt.legend(loc="upper right")

    ax_evt.set_title(
        f"Event detection | segments={len(seg0)} | coverage={event_ratio(res0.mask)*100:.1f}%"
    )

    # ======= Event bands on ALL three axes (bottom fixed) =======
    band_raw = draw_event_band(ax_raw, x, res0.mask, alpha=0.35)
    band_smooth = draw_event_band(ax_smooth, x, res0.mask, alpha=0.35)
    band_evt = draw_event_band(ax_evt, x, res0.mask, alpha=0.28)

    # If no events, show text labels
    no_text_raw = set_no_event_text(ax_raw, None, res0.mask)
    no_text_smooth = set_no_event_text(ax_smooth, None, res0.mask)
    no_text_evt = set_no_event_text(ax_evt, None, res0.mask)

    # ========= Optional: shaded spans (strong outlines) =========
    # 你现在主要靠“底部色带”识别事件段；这里保留阴影块做辅助（更显眼）
    shade_raw = []
    shade_smooth = []
    shade_evt = []

    def clear_shades():
        nonlocal shade_raw, shade_smooth, shade_evt
        for p in shade_raw:
            try:
                p.remove()
            except Exception:
                pass
        for p in shade_smooth:
            try:
                p.remove()
            except Exception:
                pass
        for p in shade_evt:
            try:
                p.remove()
            except Exception:
                pass
        shade_raw, shade_smooth, shade_evt = [], [], []

    def add_shades(segments):
        nonlocal shade_raw, shade_smooth, shade_evt
        for s, e in segments:
            shade_raw.append(ax_raw.axvspan(s, e, alpha=0.18, edgecolor="k", linewidth=0.6))
            shade_smooth.append(ax_smooth.axvspan(s, e, alpha=0.18, edgecolor="k", linewidth=0.6))
            shade_evt.append(ax_evt.axvspan(s, e, alpha=0.10, edgecolor="k", linewidth=0.6))

    add_shades(seg0)

    # ========= y-lims =========
    def autoset_ylim_pair(ax1, ax2, y1, y2):
        v1 = y1[np.isfinite(y1)]
        v2 = y2[np.isfinite(y2)]
        vals = np.concatenate([v1, v2]) if (v1.size + v2.size) > 0 else np.array([])
        if vals.size > 0:
            pad = 0.05 * (np.nanmax(vals) - np.nanmin(vals) + 1e-9)
            ylo, yhi = np.nanmin(vals) - pad, np.nanmax(vals) + pad
            ax1.set_ylim(ylo, yhi)
            ax2.set_ylim(ylo, yhi)

    def autoset_ylim_evt(env, thr_hi, thr_lo):
        vals = np.concatenate([
            env[np.isfinite(env)],
            thr_hi[np.isfinite(thr_hi)],
            thr_lo[np.isfinite(thr_lo)],
        ])
        if vals.size > 0:
            pad = 0.05 * (np.nanmax(vals) - np.nanmin(vals) + 1e-9)
            ax_evt.set_ylim(np.nanmin(vals) - pad, np.nanmax(vals) + pad)

    autoset_ylim_pair(ax_raw, ax_smooth, y_raw0, y_sm0)
    autoset_ylim_evt(res0.envelope, res0.thr_hi, res0.thr_lo)

    # =========================
    # Sliders
    # =========================
    ax_row = plt.axes([0.12, 0.38, 0.76, 0.025])
    s_row = Slider(ax=ax_row, label="row", valmin=0, valmax=n_rows - 1, valinit=row_idx0, valstep=1)

    ax_rng = plt.axes([0.12, 0.345, 0.76, 0.025])
    s_rng = RangeSlider(ax=ax_rng, label="x-window", valmin=0, valmax=T - 1, valinit=(xmin0, xmax0), valstep=1)

    ax_sig = plt.axes([0.12, 0.31, 0.76, 0.025])
    s_sig = Slider(ax=ax_sig, label="sigma (visual)", valmin=SIGMA_MIN, valmax=SIGMA_MAX, valinit=sigma0, valstep=SIGMA_STEP)

    ax_bwin = plt.axes([0.12, 0.27, 0.76, 0.02])
    s_bwin = Slider(ax=ax_bwin, label="baseline_win", valmin=1, valmax=min(T, 2000), valinit=baseline_win0, valstep=1)

    ax_ewin = plt.axes([0.12, 0.24, 0.76, 0.02])
    s_ewin = Slider(ax=ax_ewin, label="envelope_win", valmin=1, valmax=min(T, 500), valinit=env_win0, valstep=1)

    ax_twin = plt.axes([0.12, 0.21, 0.76, 0.02])
    s_twin = Slider(ax=ax_twin, label="threshold_win", valmin=1, valmax=min(T, 2000), valinit=thr_win0, valstep=1)

    ax_khi = plt.axes([0.12, 0.18, 0.76, 0.02])
    s_khi = Slider(ax=ax_khi, label="k_hi", valmin=0.5, valmax=12.0, valinit=k_hi0, valstep=0.1)

    ax_klo = plt.axes([0.12, 0.15, 0.76, 0.02])
    s_klo = Slider(ax=ax_klo, label="k_lo", valmin=0.1, valmax=12.0, valinit=k_lo0, valstep=0.1)

    ax_minlen = plt.axes([0.12, 0.12, 0.76, 0.02])
    s_minlen = Slider(ax=ax_minlen, label="min_len", valmin=1, valmax=min(T, 500), valinit=min_len0, valstep=1)

    ax_gap = plt.axes([0.12, 0.09, 0.76, 0.02])
    s_gap = Slider(ax=ax_gap, label="gap_len", valmin=0, valmax=min(T, 500), valinit=gap_len0, valstep=1)

    ax_ign = plt.axes([0.12, 0.06, 0.76, 0.02])
    s_ign = Slider(ax=ax_ign, label="ignore_prefix", valmin=0, valmax=min(T - 1, 1000), valinit=ignore_prefix0, valstep=1)

    # Buttons
    ax_btn_reset = plt.axes([0.92, 0.05, 0.05, 0.04])
    btn_reset = Button(ax_btn_reset, "Reset")

    ax_btn_export_cur = plt.axes([0.92, 0.14, 0.05, 0.04])
    btn_export_cur = Button(ax_btn_export_cur, "Export\ncurrent")

    ax_btn_export_all = plt.axes([0.92, 0.23, 0.05, 0.04])
    btn_export_all = Button(ax_btn_export_all, "Export\nall")

    # 防止 slider 内部 set_val 触发递归 update
    in_update = {"flag": False}

    def update_plot(_=None):
        nonlocal band_raw, band_smooth, band_evt
        nonlocal no_text_raw, no_text_smooth, no_text_evt
        nonlocal last_state
        if in_update["flag"]:
            return
        in_update["flag"] = True
        try:
            ridx = int(s_row.val)
            sigma = float(s_sig.val)

            baseline_win = int(s_bwin.val)
            env_win = int(s_ewin.val)
            thr_win = int(s_twin.val)
            k_hi = float(s_khi.val)
            k_lo = float(s_klo.val)
            min_len = int(s_minlen.val)
            gap_len = int(s_gap.val)
            ignore_prefix = int(s_ign.val)

            if k_lo > k_hi:
                s_klo.set_val(k_hi)
                k_lo = k_hi

            y_raw = data[ridx]
            y_sm = gaussian_smooth_nan(y_raw, sigma)

            res = detect_events(
                y_raw,
                baseline_win=baseline_win,
                envelope_win=env_win,
                threshold_win=thr_win,
                k_hi=k_hi,
                k_lo=k_lo,
                min_len=min_len,
                gap_len=gap_len,
                ignore_prefix=ignore_prefix,
            )
            segments = mask_to_segments(res.mask)

            # Update last_state (for exporting)
            last_state = {
                "row_idx": ridx,
                "raw": y_raw,
                "mask": res.mask,
                "segments": segments,
                "params": {
                    "sigma_visual": sigma,
                    "baseline_win": baseline_win,
                    "envelope_win": env_win,
                    "threshold_win": thr_win,
                    "k_hi": k_hi,
                    "k_lo": k_lo,
                    "min_len": min_len,
                    "gap_len": gap_len,
                    "ignore_prefix": ignore_prefix,
                },
            }

            # Update lines
            line_raw.set_ydata(y_raw)
            line_smooth.set_ydata(y_sm)
            line_env.set_ydata(res.envelope)
            line_thr_hi.set_ydata(res.thr_hi)
            line_thr_lo.set_ydata(res.thr_lo)

            # Update bands (remove then re-draw)
            try:
                band_raw.remove()
            except Exception:
                pass
            try:
                band_smooth.remove()
            except Exception:
                pass
            try:
                band_evt.remove()
            except Exception:
                pass

            band_raw = draw_event_band(ax_raw, x, res.mask, alpha=0.35)
            band_smooth = draw_event_band(ax_smooth, x, res.mask, alpha=0.35)
            band_evt = draw_event_band(ax_evt, x, res.mask, alpha=0.28)

            # Update "no event" texts
            no_text_raw = set_no_event_text(ax_raw, no_text_raw, res.mask)
            no_text_smooth = set_no_event_text(ax_smooth, no_text_smooth, res.mask)
            no_text_evt = set_no_event_text(ax_evt, no_text_evt, res.mask)

            # Titles
            ax_raw.set_title(f"Raw | Row {ridx}/{n_rows-1} (T={T})")
            ax_smooth.set_title(f"Gaussian smoothed (visual) | sigma={sigma:.2f}")
            ax_evt.set_title(
                f"Event detection | segments={len(segments)} | coverage={event_ratio(res.mask)*100:.1f}% | "
                f"bwin={baseline_win}, ewin={env_win}, twin={thr_win}, k_hi={k_hi:.1f}, k_lo={k_lo:.1f}, "
                f"min_len={min_len}, gap={gap_len}, ign={ignore_prefix}"
            )

            # Y-lims
            autoset_ylim_pair(ax_raw, ax_smooth, y_raw, y_sm)
            autoset_ylim_evt(res.envelope, res.thr_hi, res.thr_lo)

            # X window
            xmin, xmax = s_rng.val
            ax_raw.set_xlim(xmin, xmax)
            ax_smooth.set_xlim(xmin, xmax)
            ax_evt.set_xlim(xmin, xmax)

            # Shaded spans
            clear_shades()
            add_shades(segments)

            fig.canvas.draw_idle()
        finally:
            in_update["flag"] = False

    def on_reset(_event):
        s_row.set_val(row_idx0)
        s_rng.set_val((xmin0, xmax0))
        s_sig.set_val(sigma0)

        s_bwin.set_val(baseline_win0)
        s_ewin.set_val(env_win0)
        s_twin.set_val(thr_win0)
        s_khi.set_val(k_hi0)
        s_klo.set_val(k_lo0)
        s_minlen.set_val(min_len0)
        s_gap.set_val(gap_len0)
        s_ign.set_val(ignore_prefix0)

    s_row.on_changed(update_plot)
    s_rng.on_changed(update_plot)
    s_sig.on_changed(update_plot)

    s_bwin.on_changed(update_plot)
    s_ewin.on_changed(update_plot)
    s_twin.on_changed(update_plot)
    s_khi.on_changed(update_plot)
    s_klo.on_changed(update_plot)
    s_minlen.on_changed(update_plot)
    s_gap.on_changed(update_plot)
    s_ign.on_changed(update_plot)

    def _collect_params_snapshot(*, row_idx: int) -> dict:
        xmin, xmax = s_rng.val
        return {
            "row_idx": int(row_idx),
            "x_window": [int(xmin), int(xmax)],
            "sigma_visual": float(s_sig.val),
            "baseline_win": int(s_bwin.val),
            "envelope_win": int(s_ewin.val),
            "threshold_win": int(s_twin.val),
            "k_hi": float(s_khi.val),
            "k_lo": float(s_klo.val),
            "min_len": int(s_minlen.val),
            "gap_len": int(s_gap.val),
            "ignore_prefix": int(s_ign.val),
        }

    def _run_detect(y_raw: np.ndarray) -> np.ndarray:
        """Run detection with current slider params and return mask (0/1)."""
        baseline_win = int(s_bwin.val)
        env_win = int(s_ewin.val)
        thr_win = int(s_twin.val)
        k_hi = float(s_khi.val)
        k_lo = float(s_klo.val)
        min_len = int(s_minlen.val)
        gap_len = int(s_gap.val)
        ignore_prefix = int(s_ign.val)

        # enforce k_lo <= k_hi
        if k_lo > k_hi:
            k_lo = k_hi

        res = detect_events(
            y_raw,
            baseline_win=baseline_win,
            envelope_win=env_win,
            threshold_win=thr_win,
            k_hi=k_hi,
            k_lo=k_lo,
            min_len=min_len,
            gap_len=gap_len,
            ignore_prefix=ignore_prefix,
        )
        return res.mask

    def on_export_current(_event):
        # Best-effort use cached state; recompute mask to ensure it matches current sliders.
        ridx = int(s_row.val)
        y_raw = data[ridx]
        mask = _run_detect(y_raw)

        run_dir = make_run_dir(OUTPUT_ROOT, ALGO_NAME)
        params = _collect_params_snapshot(row_idx=ridx)
        dataset_info = {
            "xlsx_path": XLSX_PATH,
            "sheet_name": SHEET_NAME,
            "drop_non_numeric": DROP_NON_NUMERIC,
            "n_rows": int(n_rows),
            "T": int(T),
        }
        extra_meta = {
            "export_mode": "current",
            "coverage": float(event_ratio(mask)),
        }

        save_params_snapshot(
            run_dir,
            algo_name=ALGO_NAME,
            params=params,
            dataset_info=dataset_info,
            extra_meta=extra_meta,
        )
        export_row_xlsx(run_dir, row_idx=ridx, raw=y_raw, label=mask, prefix=EXPORT_PREFIX, one_based=True)
        print_export_done(run_dir, n_files=1)

    def on_export_all(_event):
        # Export ALL rows using the CURRENT slider params.
        run_dir = make_run_dir(OUTPUT_ROOT, ALGO_NAME)
        params = _collect_params_snapshot(row_idx=int(s_row.val))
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
            extra_meta={"export_mode": "all"},
        )

        n_exported = 0
        for ridx in range(n_rows):
            y_raw = data[ridx]
            mask = _run_detect(y_raw)
            export_row_xlsx(run_dir, row_idx=ridx, raw=y_raw, label=mask, prefix=EXPORT_PREFIX, one_based=True)
            n_exported += 1

        print_export_done(run_dir, n_files=n_exported)

    btn_reset.on_clicked(on_reset)
    btn_export_cur.on_clicked(on_export_current)
    btn_export_all.on_clicked(on_export_all)

    plt.show()


if __name__ == "__main__":
    main()
