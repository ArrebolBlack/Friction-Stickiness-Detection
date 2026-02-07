import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RangeSlider, Button

# =========================
# Config: 修改这里
# =========================
XLSX_PATH = "data/abstract.xlsx"
SHEET_NAME = 0          # sheet 名称或索引：0 表示第一个 sheet
DROP_NON_NUMERIC = True # 若有ID/文本列，建议 True（会自动丢弃非数值列）
INIT_ROW = 0            # 初始显示第几行（0-based）
INIT_WINDOW = 300       # 初始横向窗口宽度（点数）；None 表示全显示

SIGMA_INIT = 2.0        # 初始 sigma
SIGMA_MIN = 0.0         # 允许 0（相当于不平滑）
SIGMA_MAX = 20.0        # 按需调大/调小
SIGMA_STEP = 0.1        # 滑块步长
# =========================


def gaussian_kernel1d(sigma: float, radius=None) -> np.ndarray:
    """1D Gaussian kernel."""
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
    """
    Gaussian smoothing that ignores NaNs via weighted normalization:
      smooth(y) = conv(y*mask, k) / conv(mask, k)
    radius 默认取 ceil(3*sigma)，会随 sigma 自动变化。
    """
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


def main():
    data, _ = load_xlsx_as_row_timeseries(
        XLSX_PATH, sheet_name=SHEET_NAME, drop_non_numeric=DROP_NON_NUMERIC
    )

    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"数据维度异常：{data.shape}。请确认 xlsx 中每行是一条时间序列、且有数值列。")

    n_rows, T = data.shape
    row_idx0 = int(np.clip(INIT_ROW, 0, n_rows - 1))

    x = np.arange(T)
    y0 = data[row_idx0]

    # 初始窗口
    if INIT_WINDOW is None or INIT_WINDOW >= T:
        xmin0, xmax0 = 0, T - 1
    else:
        xmin0, xmax0 = 0, min(T - 1, INIT_WINDOW - 1)

    # 初始 sigma
    sigma0 = float(np.clip(SIGMA_INIT, SIGMA_MIN, SIGMA_MAX))
    y0_s = gaussian_smooth_nan(y0, sigma0)

    plt.rcParams["figure.figsize"] = (11, 9)
    fig, (ax_raw, ax_smooth) = plt.subplots(nrows=2, ncols=1, sharex=True)
    plt.subplots_adjust(bottom=0.34, hspace=0.18)

    # Raw plot
    (line_raw,) = ax_raw.plot(x, y0, lw=1.0)
    ax_raw.set_title(f"Raw | Row {row_idx0} / {n_rows-1}   (T={T})")
    ax_raw.set_ylabel("value")
    ax_raw.set_xlim(xmin0, xmax0)

    # Smoothed plot
    (line_smooth,) = ax_smooth.plot(x, y0_s, lw=1.0)
    ax_smooth.set_title(f"Gaussian smoothed | sigma={sigma0:.2f}")
    ax_smooth.set_xlabel("time index")
    ax_smooth.set_ylabel("value")
    ax_smooth.set_xlim(xmin0, xmax0)

    def autoset_ylim(y_raw, y_sm):
        vals = np.concatenate([y_raw[np.isfinite(y_raw)], y_sm[np.isfinite(y_sm)]])
        if vals.size > 0:
            pad = 0.05 * (np.nanmax(vals) - np.nanmin(vals) + 1e-9)
            ylo, yhi = np.nanmin(vals) - pad, np.nanmax(vals) + pad
            ax_raw.set_ylim(ylo, yhi)
            ax_smooth.set_ylim(ylo, yhi)

    autoset_ylim(y0, y0_s)

    # --- sliders ---
    # Row Slider
    ax_row = plt.axes([0.12, 0.22, 0.76, 0.03])
    s_row = Slider(ax=ax_row, label="row", valmin=0, valmax=n_rows - 1,
                   valinit=row_idx0, valstep=1)

    # X window RangeSlider
    ax_rng = plt.axes([0.12, 0.16, 0.76, 0.03])
    s_rng = RangeSlider(ax=ax_rng, label="x-window", valmin=0, valmax=T - 1,
                        valinit=(xmin0, xmax0), valstep=1)

    # Sigma Slider
    ax_sig = plt.axes([0.12, 0.10, 0.76, 0.03])
    s_sig = Slider(ax=ax_sig, label="sigma", valmin=SIGMA_MIN, valmax=SIGMA_MAX,
                   valinit=sigma0, valstep=SIGMA_STEP)

    # Reset Button
    ax_btn = plt.axes([0.90, 0.095, 0.08, 0.10])
    btn = Button(ax_btn, "Reset")

    def update_plot(_=None):
        ridx = int(s_row.val)
        sigma = float(s_sig.val)

        y_raw = data[ridx]
        y_sm = gaussian_smooth_nan(y_raw, sigma)

        line_raw.set_ydata(y_raw)
        line_smooth.set_ydata(y_sm)

        ax_raw.set_title(f"Raw | Row {ridx} / {n_rows-1}   (T={T})")
        ax_smooth.set_title(f"Gaussian smoothed | sigma={sigma:.2f}")

        autoset_ylim(y_raw, y_sm)

        xmin, xmax = s_rng.val
        ax_raw.set_xlim(xmin, xmax)
        ax_smooth.set_xlim(xmin, xmax)

        fig.canvas.draw_idle()

    def on_reset(_event):
        s_row.set_val(row_idx0)
        s_rng.set_val((xmin0, xmax0))
        s_sig.set_val(sigma0)

    s_row.on_changed(update_plot)
    s_rng.on_changed(update_plot)
    s_sig.on_changed(update_plot)
    btn.on_clicked(on_reset)

    plt.show()


if __name__ == "__main__":
    main()
