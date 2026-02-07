# README — 摩擦黏滑现象检测 — XLSX 行事件序列可视化与事件检测工具集

本仓库包含一组 **“按行读取 xlsx 时间序列 → 可视化 → 事件检测（event mask + segments）”** 的脚本。数据假设为：**xlsx 每一行是一条 1D 时间序列**（行数 = 数据条数，列数 = 时间长度 T）。

---

## 1) 环境依赖

建议使用 Python ≥ 3.9。

安装依赖（最小集合）：

```bash
pip install numpy pandas matplotlib scipy openpyxl
```

---

## 2) 数据格式约定

* 输入：`xlsx` 文件（如 `data/abstract.xlsx`）
* 每一行：一条时间序列
* 每一列：一个采样点（index 0..T-1）
* 若存在 ID/文本列：

  * 这些脚本默认会 `to_numeric(..., errors="coerce")` 并自动丢弃全空列（推荐保持默认）

---

## 3) 快速开始

1. 把数据放到 `data/abstract.xlsx`（或修改脚本里的 `XLSX_PATH`）。
2. 运行你需要的脚本：

### (A) 只看数据（raw + 高斯平滑）

```bash
python plot_data.py
```

### (B) 事件检测（双阈值/滞回 hysteresis + 可视化）

```bash
python viewer_with_events.py
```

### (C) 能量包络（RMS envelope）+ 单阈值检测 + 可视化

```bash
python viewer_energy_envelope.py
```

---

## 4) 脚本总览

---

### 4.1 `plot_data.py` — 基础浏览器（Raw + Gaussian）

用途：

* 按行读取 xlsx；
* 显示 Raw 和 Gaussian smoothing 曲线；
* 用 Slider/RangeSlider 快速切换 row、sigma、横向窗口。 

你会看到：

* 两个子图：Raw / Smoothed；
* 交互控件：`row`、`x-window`、`sigma`、Reset。

---

### 4.2 `event_detection.py` — 核心检测库

用途：

* 把检测逻辑封装成函数（返回 `mask/envelope/baseline/highpass/thr_hi/thr_lo`），供 viewer 调用；
* 关键设计：`ignore_prefix` 后再做阈值/检测，避免前段瞬态污染；并且只在 tail 上运行，再 pad 回全长，便于稳定可视化。 

核心流程（概念上）：

1. 插值填补 NaN；
2. baseline（rolling mean）去趋势；
3. envelope（rolling mean of |highpass|）；
4. threshold（rolling mean + MAD-sigma 近似）；
5. hysteresis（thr_hi 开启、thr_lo 关闭）；
6. gap filling + short-run removal；
7. pad 回原长度并输出所有中间量。 

---

### 4.3 `viewer_with_events.py` — 事件检测交互式可视化

用途：

* 读取 xlsx；
* 画三层：Raw / Gaussian(仅视觉) / envelope+阈值；
* 底部色带 + 可选阴影块标注检测出的事件段（segments）；并提供一堆 slider 调参。 

主要参数（滑块）：

* `row`：切换样本
* `x-window`：横向放大/缩小
* `sigma`：仅用于“显示更顺滑”（检测本身走 `detect_events` 的逻辑）
* `baseline_win / envelope_win / threshold_win`
* `k_hi / k_lo`：滞回上下阈值系数
* `min_len / gap_len`：后处理（去短段、补小洞）
* `ignore_prefix`：忽略前缀

---

### 4.4 `viewer_energy_envelope.py` — RMS 包络 + 单阈值检测交互式可视化

用途：

* 类似 `viewer_with_events.py`，但检测逻辑是：
  baseline 去趋势 → RMS 能量包络（RMS envelope）→ **全局阈值**（post-ignore 区域上计算 `median + k*MAD-sigma`）→ mask → 后处理。

UI 与可视化：

* Raw / Smoothed / Envelope+threshold 三图；
* 底部 event band + 可选阴影段；
* slider：`sigma, baseline_win, env_win, thr_k, min_len, gap_len, ignore_prefix`。 

⚠️ 重要说明
这里的阈值基于 `median` 假设“事件占比不大”。如果事件覆盖率可能 >50%，median 会被事件本身拉高，导致阈值偏移（漏检）。这时更推荐：**直接在 Gaussian 输出曲线 y_sm 上用阈值比较**，并配套阈值-coverage 曲线辅助选阈值（见 4.6）。

---

### 4.5 `algo1.py` — 最小可读算法原型

用途：

* 把检测逻辑压缩成最短版本，方便理解与快速改动：

  * baseline（均值滤波）→ env（|highpass| 平滑）→ rolling median+MAD（用均值滤波近似）→ hysteresis → 后处理。
* 注意：这里的 rolling median/MAD 是“快但近似”的版本。

适用场景：

* 快速试参、验证思路、对比不同阈值策略时。

---

### 4.6 `viewer_threshold.py` — “Gaussian 后曲线 y_sm 直接阈值比较 + coverage 曲线 + Auto thr”


核心理念：

* **检测作用在 Gaussian 输出 `y_sm` 上**：`mask = (y_sm > t)`
* coverage 曲线定义：`coverage(t) = P(y_sm > t) * 100%`（在 ignore_prefix 之后的区域统计）
* 图3图4（阈值曲线+检测）都作用在 `y_sm`，而不是“阈值本身”。

Auto threshold（按钮）做什么：

* 在 `coverage(t)` 上算斜率，找“斜率很小的长平台”（plateau），取平台中心阈值作为自动阈值；
* 图3会有两条竖线：手动阈值 `thr`（虚线）+ 自动阈值 `thr_auto`（点划线）;
* 自动阈值当前效果较差，仅供参考，手动阈值为主


---

## 5) 目录结构

```text
project/
  data/
    abstract.xlsx
  plot_data.py
  event_detection.py
  viewer_with_events.py
  viewer_energy_envelope.py
  viewer_threshold.py   
  algo1.py
```

---

## 6) 调参建议

1. **先看数据形态**
   用 `plot_data.py` 看 raw 与 Gaussian（sigma 先小一点）。

2. **有明显“能量突起”的事件**（比如振动、冲击）
   用 `viewer_with_events.py` 的 envelope+滞回会更稳：

* `baseline_win`：大一些（去掉慢漂移）
* `envelope_win`：小一些（包络不要太糊）
* `threshold_win`：与 baseline 同量级或稍小
* `k_hi/k_lo`：先保证不漏检，再控误检（k_lo ≤ k_hi）

3. **事件占比可能很高（>50%）**
   优先用 `viewer_threshold_curve.py`（y_sm 直接阈值比较 + coverage 辅助选阈值），而不是 median-based 的全局阈值（你指出的问题属于典型 failure mode）。

---

## 7) 常见问题

### Q1: 为什么要 `ignore_prefix`？

很多传感器/轨迹前段有启动瞬态或噪声，阈值估计会被污染；`event_detection.py` 明确把检测在 tail 上跑完再 pad 回去，就是为了解决这个。

### Q2: 为什么要 gap filling / remove short runs？

* gap filling：避免事件段内部出现小“断点”导致分裂；
* remove short runs：过滤偶发毛刺造成的短假事件。

---
