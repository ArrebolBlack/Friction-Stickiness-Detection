import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RangeSlider, Button
from scipy.ndimage import uniform_filter1d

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

# --- Gaussian smoothing (第二窗口，也用于检测输入) ---
SIGMA_INIT = 2.0
SIGMA_MIN = 0.0
SIGMA_MAX = 20.0
SIGMA_STEP = 0.1

# --- Energy envelope detector defaults (基于 Gaussian 后数据) ---
BASELINE_WIN_INIT = 400   # 去低频漂移（=1 表示不去）
ENV_WIN_INIT = 25         # RMS 包络平滑窗口
THR_K_INIT = 6.0          # 阈值强度（越大越严格）
MIN_LEN_INIT = 10         # 最短事件长度
GAP_LEN_INIT = 8          # 补小空洞长度
IGNORE_PREFIX_INIT = 100  # 忽略前缀（噪声区）
# =========================

# >>> ADD: export config
OUTPUT_ROOT = "output"
ALGO_NAME = "viewer_energy_envelope"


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


def robust_mad_sigma(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 1e-12
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-12
    return 1.4826 * mad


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


def draw_ignore_region(ax, ignore_prefix: int, *, alpha=0.12):
    if ignore_prefix <= 0:
        return None
    return ax.axvspan(0, ignore_prefix, alpha=alpha, linewidth=0)


def detect_by_energy_envelope(
    y_sm: np.ndarray,
    *,
    baseline_win: int = 400,
    env_win: int = 25,
    thr_k: float = 6.0,
    min_len: int = 10,
    gap_len: int = 8,
    ignore_prefix: int = 100,
):
    y_sm = np.asarray(y_sm, dtype=float)
    T = y_sm.size
    idx = np.arange(T)

    valid = np.isfinite(y_sm)
    if not np.any(valid):
        return np.zeros(T, bool), np.zeros(T, float), np.inf, np.zeros(T), np.zeros(T)

    if not np.all(valid):
        y_f = y_sm.copy()
        y_f[~valid] = np.interp(idx[~valid], idx[valid], y_sm[valid])
    else:
        y_f = y_sm

    baseline_win = int(max(1, baseline_win))
    env_win = int(max(1, env_win))
    ignore_prefix = int(np.clip(ignore_prefix, 0, max(0, T - 1)))
    min_len = int(max(1, min_len))
    gap_len = int(max(0, gap_len))

    if baseline_win <= 1:
        baseline = np.zeros_like(y_f)
        y_hp = y_f
    else:
        baseline = uniform_filter1d(y_f, size=baseline_win, mode="nearest")
        y_hp = y_f - baseline

    energy = y_hp * y_hp
    env_energy = uniform_filter1d(energy, size=env_win, mode="nearest")
    envelope = np.sqrt(np.maximum(env_energy, 0.0))

    post = envelope[ignore_prefix:] if ignore_prefix < T else np.array([], dtype=float)
    post = post[np.isfinite(post)]
    if post.size == 0:
        thr = np.inf
    else:
        med = np.median(post)
        sig = robust_mad_sigma(post)
        thr = float(med + float(thr_k) * sig)

    mask = envelope > thr
    if ignore_prefix > 0:
        mask[:ignore_prefix] = False

    mask = fill_small_gaps(mask, gap_len=gap_len)
    mask = remove_short_runs(mask, min_len=min_len)

    return mask, envelope, thr, y_hp, baseline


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
    baseline_win0 = int(np.clip(BASELINE_WIN_INIT, 1, T))
    env_win0 = int(np.clip(ENV_WIN_INIT, 1, T))
    thr_k0 = float(THR_K_INIT)
    min_len0 = int(np.clip(MIN_LEN_INIT, 1, T))
    gap_len0 = int(np.clip(GAP_LEN_INIT, 0, T))
    ignore_prefix0 = int(np.clip(IGNORE_PREFIX_INIT, 0, T - 1))

    y_raw0 = data[row_idx0]
    y_sm0 = gaussian_smooth_nan(y_raw0, sigma0)

    mask0, env0, thr0, yhp0, base0 = detect_by_energy_envelope(
        y_sm0,
        baseline_win=baseline_win0,
        env_win=env_win0,
        thr_k=thr_k0,
        min_len=min_len0,
        gap_len=gap_len0,
        ignore_prefix=ignore_prefix0,
    )
    seg0 = mask_to_segments(mask0)

    plt.rcParams["figure.figsize"] = (12, 11)
    fig, (ax_raw, ax_smooth, ax_evt) = plt.subplots(nrows=3, ncols=1, sharex=True)
    plt.subplots_adjust(bottom=0.44, hspace=0.18)

    (line_raw,) = ax_raw.plot(x, y_raw0, lw=1.0)
    ax_raw.set_title(f"Raw | Row {row_idx0}/{n_rows-1} (T={T})")
    ax_raw.set_ylabel("value")
    ax_raw.set_xlim(xmin0, xmax0)
    ax_raw.grid(True, alpha=0.18)

    (line_smooth,) = ax_smooth.plot(x, y_sm0, lw=1.0)
    ax_smooth.set_title(f"Gaussian smoothed (used for detection) | sigma={sigma0:.2f}")
    ax_smooth.set_ylabel("value")
    ax_smooth.set_xlim(xmin0, xmax0)
    ax_smooth.grid(True, alpha=0.18)

    (line_env,) = ax_evt.plot(x, env0, lw=1.0, label="energy envelope (RMS)")
    (line_thr,) = ax_evt.plot(x, np.full_like(env0, thr0, dtype=float), lw=1.0, label="threshold (post-ignore)")
    ax_evt.set_xlabel("distance index")
    ax_evt.set_ylabel("envelope")
    ax_evt.set_xlim(xmin0, xmax0)
    ax_evt.grid(True, alpha=0.22)
    ax_evt.legend(loc="upper right")

    ax_evt.set_title(
        f"Energy-envelope detection | segments={len(seg0)} | coverage={event_ratio(mask0)*100:.1f}% | "
        f"bwin={baseline_win0}, env_win={env_win0}, thr_k={thr_k0:.1f}, min_len={min_len0}, gap={gap_len0}, ign={ignore_prefix0}"
    )

    band_raw = draw_event_band(ax_raw, x, mask0, alpha=0.35)
    band_smooth = draw_event_band(ax_smooth, x, mask0, alpha=0.35)
    band_evt = draw_event_band(ax_evt, x, mask0, alpha=0.28)

    no_text_raw = set_no_event_text(ax_raw, None, mask0)
    no_text_smooth = set_no_event_text(ax_smooth, None, mask0)
    no_text_evt = set_no_event_text(ax_evt, None, mask0)

    ign_patch_raw = draw_ignore_region(ax_raw, ignore_prefix0, alpha=0.12)
    ign_patch_smooth = draw_ignore_region(ax_smooth, ignore_prefix0, alpha=0.12)
    ign_patch_evt = draw_ignore_region(ax_evt, ignore_prefix0, alpha=0.10)

    shade_raw, shade_smooth, shade_evt = [], [], []

    def clear_shades():
        nonlocal shade_raw, shade_smooth, shade_evt
        for p in shade_raw + shade_smooth + shade_evt:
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

    def autoset_ylim_pair(ax1, ax2, y1, y2):
        v1 = y1[np.isfinite(y1)]
        v2 = y2[np.isfinite(y2)]
        vals = np.concatenate([v1, v2]) if (v1.size + v2.size) > 0 else np.array([])
        if vals.size > 0:
            pad = 0.05 * (np.nanmax(vals) - np.nanmin(vals) + 1e-9)
            ylo, yhi = np.nanmin(vals) - pad, np.nanmax(vals) + pad
            ax1.set_ylim(ylo, yhi)
            ax2.set_ylim(ylo, yhi)

    def autoset_ylim_evt(env):
        v = env[np.isfinite(env)]
        if v.size > 0:
            pad = 0.08 * (np.nanmax(v) - np.nanmin(v) + 1e-9)
            ax_evt.set_ylim(np.nanmin(v) - pad, np.nanmax(v) + pad)

    autoset_ylim_pair(ax_raw, ax_smooth, y_raw0, y_sm0)
    autoset_ylim_evt(env0)

    # =========================
    # Sliders
    # =========================
    ax_row = plt.axes([0.12, 0.38, 0.76, 0.025])
    s_row = Slider(ax=ax_row, label="row", valmin=0, valmax=n_rows - 1, valinit=row_idx0, valstep=1)

    ax_rng = plt.axes([0.12, 0.345, 0.76, 0.025])
    s_rng = RangeSlider(ax=ax_rng, label="x-window", valmin=0, valmax=T - 1, valinit=(xmin0, xmax0), valstep=1)

    ax_sig = plt.axes([0.12, 0.31, 0.76, 0.025])
    s_sig = Slider(ax=ax_sig, label="sigma (Gaussian)", valmin=SIGMA_MIN, valmax=SIGMA_MAX, valinit=sigma0, valstep=SIGMA_STEP)

    ax_bwin = plt.axes([0.12, 0.27, 0.76, 0.02])
    s_bwin = Slider(ax=ax_bwin, label="baseline_win (remove drift)", valmin=1, valmax=min(T, 3000), valinit=baseline_win0, valstep=1)

    ax_ewin = plt.axes([0.12, 0.24, 0.76, 0.02])
    s_ewin = Slider(ax=ax_ewin, label="env_win (energy RMS)", valmin=1, valmax=min(T, 2000), valinit=env_win0, valstep=1)

    ax_thr = plt.axes([0.12, 0.21, 0.76, 0.02])
    s_thr = Slider(ax=ax_thr, label="thr_k (median + k*MAD) [post-ignore]", valmin=0.0, valmax=20.0, valinit=thr_k0, valstep=0.1)

    ax_minlen = plt.axes([0.12, 0.18, 0.76, 0.02])
    s_minlen = Slider(ax=ax_minlen, label="min_len", valmin=1, valmax=min(T, 1000), valinit=min_len0, valstep=1)

    ax_gap = plt.axes([0.12, 0.15, 0.76, 0.02])
    s_gap = Slider(ax=ax_gap, label="gap_len", valmin=0, valmax=min(T, 1000), valinit=gap_len0, valstep=1)

    ax_ign = plt.axes([0.12, 0.12, 0.76, 0.02])
    s_ign = Slider(ax=ax_ign, label="ignore_prefix (noise)", valmin=0, valmax=min(T - 1, 5000), valinit=ignore_prefix0, valstep=1)

    # =========================
    # Buttons (use your new layout)
    # =========================
    ax_btn_reset = plt.axes([0.92, 0.05, 0.05, 0.04])
    btn_reset = Button(ax_btn_reset, "Reset")

    ax_btn_export_cur = plt.axes([0.92, 0.14, 0.05, 0.04])
    btn_export_cur = Button(ax_btn_export_cur, "Export\ncurrent")

    ax_btn_export_all = plt.axes([0.92, 0.23, 0.05, 0.04])
    btn_export_all = Button(ax_btn_export_all, "Export\nall")

    in_update = {"flag": False}

    def _collect_params() -> dict:
        xmin, xmax = s_rng.val
        return {
            "row": int(s_row.val),
            "x_window": [int(xmin), int(xmax)],
            "sigma": float(s_sig.val),
            "baseline_win": int(s_bwin.val),
            "env_win": int(s_ewin.val),
            "thr_k": float(s_thr.val),
            "min_len": int(s_minlen.val),
            "gap_len": int(s_gap.val),
            "ignore_prefix": int(s_ign.val),
        }

    def _detect_mask_for_row(ridx: int, params: dict) -> np.ndarray:
        y_raw = data[ridx]
        y_sm = gaussian_smooth_nan(y_raw, params["sigma"])
        mask, env, thr, yhp, base = detect_by_energy_envelope(
            y_sm,
            baseline_win=params["baseline_win"],
            env_win=params["env_win"],
            thr_k=params["thr_k"],
            min_len=params["min_len"],
            gap_len=params["gap_len"],
            ignore_prefix=params["ignore_prefix"],
        )
        return mask

    def update_plot(_=None):
        nonlocal band_raw, band_smooth, band_evt
        nonlocal no_text_raw, no_text_smooth, no_text_evt
        nonlocal ign_patch_raw, ign_patch_smooth, ign_patch_evt

        if in_update["flag"]:
            return
        in_update["flag"] = True
        try:
            ridx = int(s_row.val)
            sigma = float(s_sig.val)

            baseline_win = int(s_bwin.val)
            env_win = int(s_ewin.val)
            thr_k = float(s_thr.val)
            min_len = int(s_minlen.val)
            gap_len = int(s_gap.val)
            ignore_prefix = int(s_ign.val)

            y_raw = data[ridx]
            y_sm = gaussian_smooth_nan(y_raw, sigma)

            mask, env, thr, yhp, base = detect_by_energy_envelope(
                y_sm,
                baseline_win=baseline_win,
                env_win=env_win,
                thr_k=thr_k,
                min_len=min_len,
                gap_len=gap_len,
                ignore_prefix=ignore_prefix,
            )
            segments = mask_to_segments(mask)

            line_raw.set_ydata(y_raw)
            line_smooth.set_ydata(y_sm)
            line_env.set_ydata(env)
            line_thr.set_ydata(np.full_like(env, thr, dtype=float))

            for b in (band_raw, band_smooth, band_evt):
                try:
                    b.remove()
                except Exception:
                    pass
            band_raw = draw_event_band(ax_raw, x, mask, alpha=0.35)
            band_smooth = draw_event_band(ax_smooth, x, mask, alpha=0.35)
            band_evt = draw_event_band(ax_evt, x, mask, alpha=0.28)

            no_text_raw = set_no_event_text(ax_raw, no_text_raw, mask)
            no_text_smooth = set_no_event_text(ax_smooth, no_text_smooth, mask)
            no_text_evt = set_no_event_text(ax_evt, no_text_evt, mask)

            for p in (ign_patch_raw, ign_patch_smooth, ign_patch_evt):
                if p is not None:
                    try:
                        p.remove()
                    except Exception:
                        pass
            ign_patch_raw = draw_ignore_region(ax_raw, ignore_prefix, alpha=0.12)
            ign_patch_smooth = draw_ignore_region(ax_smooth, ignore_prefix, alpha=0.12)
            ign_patch_evt = draw_ignore_region(ax_evt, ignore_prefix, alpha=0.10)

            ax_raw.set_title(f"Raw | Row {ridx}/{n_rows-1} (T={T})")
            ax_smooth.set_title(f"Gaussian smoothed (used for detection) | sigma={sigma:.2f}")
            ax_evt.set_title(
                f"Energy-envelope detection | segments={len(segments)} | coverage={event_ratio(mask)*100:.1f}% | "
                f"bwin={baseline_win}, env_win={env_win}, thr_k={thr_k:.1f}, min_len={min_len}, gap={gap_len}, ign={ignore_prefix}"
            )

            autoset_ylim_pair(ax_raw, ax_smooth, y_raw, y_sm)
            autoset_ylim_evt(env)

            xmin, xmax = s_rng.val
            ax_raw.set_xlim(xmin, xmax)
            ax_smooth.set_xlim(xmin, xmax)
            ax_evt.set_xlim(xmin, xmax)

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
        s_thr.set_val(thr_k0)
        s_minlen.set_val(min_len0)
        s_gap.set_val(gap_len0)
        s_ign.set_val(ignore_prefix0)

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

        mask = _detect_mask_for_row(ridx, params)
        export_row_xlsx(run_dir, row_idx=ridx, raw=data[ridx], label=mask.astype(np.uint8), prefix="curve", one_based=True)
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
            mask = _detect_mask_for_row(ridx, params)
            export_row_xlsx(run_dir, row_idx=ridx, raw=data[ridx], label=mask.astype(np.uint8), prefix="curve", one_based=True)
            n_files += 1

        print_export_done(run_dir, n_files=n_files)

    s_row.on_changed(update_plot)
    s_rng.on_changed(update_plot)
    s_sig.on_changed(update_plot)
    s_bwin.on_changed(update_plot)
    s_ewin.on_changed(update_plot)
    s_thr.on_changed(update_plot)
    s_minlen.on_changed(update_plot)
    s_gap.on_changed(update_plot)
    s_ign.on_changed(update_plot)

    btn_reset.on_clicked(on_reset)
    btn_export_cur.on_clicked(on_export_current)
    btn_export_all.on_clicked(on_export_all)

    plt.show()


if __name__ == "__main__":
    main()
