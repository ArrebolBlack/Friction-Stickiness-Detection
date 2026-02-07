#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_utils.py

可复用导出工具：给“按行是一条时间序列”的事件检测/可视化脚本提供统一导出能力。

目标输出结构：
  output/
    YYYYmmdd_HHMMSS_<algo_name>/
      curve_1_data.xlsx
      curve_2_data.xlsx
      ...
      params.json   # 参数快照（必须保留）

每个 curve_i_data.xlsx 两列：
  1) raw_value : 原始数据点（按时间/索引顺序）
  2) label     : 逐点 0/1 标签（事件=1，非事件=0）

API 约定：
  - make_run_dir(output_root, algo_name) -> Path
  - export_row_xlsx(run_dir, row_idx, raw, label, prefix="curve", one_based=True)
  - save_params_snapshot(run_dir, algo_name, params, dataset_info=None, extra_meta=None)

依赖：numpy, pandas, openpyxl（pandas.to_excel 使用）
"""

from __future__ import annotations

import datetime as _dt
import json as _json
import platform as _platform
import sys as _sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd


# -------------------------
# Internals
# -------------------------
def _now_timestamp() -> str:
    """Return local timestamp string: YYYYmmdd_HHMMSS."""
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def sanitize_name(name: str, *, fallback: str = "algo") -> str:
    """
    Sanitize a string for folder/file naming.
    Keep [A-Za-z0-9._-]; replace others with '_'.
    """
    if name is None:
        return fallback
    s = str(name).strip()
    if not s:
        return fallback
    out = []
    for ch in s:
        if ch.isalnum() or ch in "._-":
            out.append(ch)
        else:
            out.append("_")
    s2 = "".join(out)
    return s2 if s2 else fallback


def _to_jsonable(x: Any) -> Any:
    """Convert common numpy/pandas objects into JSON-serializable Python types."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)

    if isinstance(x, np.ndarray):
        return x.tolist()

    if isinstance(x, (pd.Series,)):
        return x.to_list()
    if isinstance(x, (pd.DataFrame,)):
        return x.to_dict(orient="list")

    if isinstance(x, Path):
        return str(x)

    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]

    if isinstance(x, (str, int, float, bool)) or x is None:
        return x

    return str(x)


def _normalize_label_01(label: Union[np.ndarray, list], *, strict: bool = True) -> np.ndarray:
    """
    Normalize label array to int {0,1}.
    - bool -> {0,1}
    - strict=True: require values already in {0,1} (allow tiny numerical noise)
    - strict=False: map (label > 0) -> 1 else 0
    """
    lab = np.asarray(label)
    if lab.dtype == bool:
        return lab.astype(np.uint8)

    try:
        lab_f = lab.astype(float)
    except Exception as e:
        raise ValueError(f"Label cannot be converted to numeric array: {e}") from e

    finite = np.isfinite(lab_f)
    if not np.all(finite):
        raise ValueError("Label contains NaN/Inf. Please provide explicit 0/1 labels for all points.")

    if strict:
        tol = 1e-6
        is0 = np.abs(lab_f - 0.0) <= tol
        is1 = np.abs(lab_f - 1.0) <= tol
        if not np.all(is0 | is1):
            uniq = np.unique(lab_f[~(is0 | is1)])
            raise ValueError(
                "Label values must be explicit 0/1 (strict mode). "
                f"Found non-0/1 values (examples): {uniq[:10]}"
            )
        return np.where(is1, 1, 0).astype(np.uint8)

    return (lab_f > 0.0).astype(np.uint8)


# -------------------------
# Public API
# -------------------------
def make_run_dir(
    output_root: Union[str, Path],
    algo_name: str,
    *,
    timestamp: Optional[str] = None,
    exist_ok: bool = False,
) -> Path:
    """
    Create a new run directory:
      <output_root>/<timestamp>_<algo_name>/

    If exist_ok=False and folder exists, append _v2/_v3...

    Returns:
      Path to created run directory.
    """
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)

    ts = timestamp or _now_timestamp()
    algo = sanitize_name(algo_name, fallback="algo")

    run_dir = root / f"{ts}_{algo}"
    if exist_ok:
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    if not run_dir.exists():
        run_dir.mkdir(parents=True, exist_ok=False)
        return run_dir

    k = 2
    while True:
        cand = root / f"{ts}_{algo}_v{k}"
        if not cand.exists():
            cand.mkdir(parents=True, exist_ok=False)
            return cand
        k += 1


def export_row_xlsx(
    run_dir: Union[str, Path],
    *,
    row_idx: int,
    raw: Union[np.ndarray, list],
    label: Union[np.ndarray, list],
    prefix: str = "curve",
    one_based: bool = True,
    strict_label_01: bool = True,
    engine: str = "openpyxl",
) -> Path:
    """
    Export one row to Excel with columns: raw_value, label.
    Filename: <prefix>_<rowid>_data.xlsx where rowid = row_idx+1 if one_based else row_idx.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_arr = np.asarray(raw, dtype=float).ravel()
    lab_arr = _normalize_label_01(label, strict=strict_label_01).ravel()

    if raw_arr.shape[0] != lab_arr.shape[0]:
        raise ValueError(f"raw length {raw_arr.shape[0]} != label length {lab_arr.shape[0]}")

    idx_for_name = int(row_idx) + 1 if one_based else int(row_idx)
    prefix_s = sanitize_name(prefix, fallback="curve")
    out_path = run_dir / f"{prefix_s}_{idx_for_name}_data.xlsx"

    df_out = pd.DataFrame({"raw_value": raw_arr, "label": lab_arr.astype(np.uint8)})
    df_out.to_excel(out_path, index=False, engine=engine)
    return out_path


def save_params_snapshot(
    run_dir: Union[str, Path],
    *,
    algo_name: str,
    params: Dict[str, Any],
    dataset_info: Optional[Dict[str, Any]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
    filename: str = "params.json",
) -> Path:
    """
    Save a JSON snapshot of parameters and runtime metadata.

    payload structure:
      {
        timestamp, algo_name, params, dataset_info,
        env: {python, platform},
        extra_meta (optional)
      }
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "timestamp": _now_timestamp(),
        "algo_name": algo_name,
        "params": params,
        "dataset_info": dataset_info or {},
        "env": {
            "python": _sys.version.replace("\n", " "),
            "platform": _platform.platform(),
        },
    }
    if extra_meta:
        payload["extra_meta"] = extra_meta

    out_path = run_dir / filename
    with out_path.open("w", encoding="utf-8") as f:
        _json.dump(_to_jsonable(payload), f, ensure_ascii=False, indent=2)
    return out_path


def print_export_done(run_dir: Union[str, Path], *, n_files: int) -> None:
    """Optional helper for UI: print a simple export summary to console."""
    run_dir = Path(run_dir)
    print(f"[EXPORT] Done: {n_files} file(s) -> {run_dir.resolve()}")
