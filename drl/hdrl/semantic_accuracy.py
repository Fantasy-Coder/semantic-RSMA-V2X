# -*- coding: utf-8 -*-
"""hdrl.semantic_accuracy —— 真实语义精度表 A(rho, gamma) 的加载与插值。

数据来源（优先新表，缺失时回退旧归档）：
  1. 新表（后台重训，最终口径）：
     project-main/semantic/results/v2x_domain/bleu_vs_rho_snr.json
  2. 旧归档（当前快速测试用，meta 中明确标记 fallback）：
     E:/Graduation_project/_archive/project-main-code-before-engineering-20261222/
         results/sem_deepsc_big/bleu_vs_rho_snr.json

表内容：7 档 rho={1, .85, .70, .55, .40, .30, .25} x SNR={0, 5, 10, 15, 20} dB，
值为 BLEU-1（[0,1]）。JSON key 形如 "rho=0.250_snr=0dB"。

离散压缩档位约定（与任务级环境动作一致）：
    RHO_LEVELS = (0.25, 0.30, 0.40, 0.55, 0.70, 0.85, 1.00)
    index 0..6 依次对应上述 rho（index 越大压缩越轻/精度越高）。
    环境动作既可直接给 level index（整数），也可给任意 rho∈(0,1] 由
    snap_rho_level() 四舍五入到最近档位。

插值：rho 档位上双线性（档位内精确取值），SNR 维度为 dB 线性插值；
gamma 超出 [0,20] dB 时裁剪到表格边界（0 dB 以下统一取 0 dB 行）。
"""

from __future__ import annotations

import json
import os
import re
import time

import numpy as np

# ---- 离散压缩档位（升序，index 0..6）----
RHO_LEVELS = (0.25, 0.30, 0.40, 0.55, 0.70, 0.85, 1.00)
SNR_GRID_DB = (0.0, 5.0, 10.0, 15.0, 20.0)
CODEC_RATIOS = tuple(d / 16 for d in (4, 5, 7, 9, 12, 14, 16))

# ---- 默认路径：新表优先，旧归档回退 ----
_HERE = os.path.dirname(os.path.abspath(__file__))
_DRL_ROOT = os.path.dirname(_HERE)  # .../project-main/drl
_PROJECT_ROOT = os.path.dirname(_DRL_ROOT)  # .../project-main
DEFAULT_NEW_TABLE_PATH = os.path.join(
    _PROJECT_ROOT, "semantic", "results", "v2x_domain", "greedy_bleu1.json"
)
ROAD_TABLE_PATH = os.path.join(os.path.dirname(DEFAULT_NEW_TABLE_PATH), "road_bleu1.json")
DEFAULT_ARCHIVE_TABLE_PATH = os.path.join(
    os.path.dirname(_PROJECT_ROOT),
    "_archive",
    "project-main-code-before-engineering-20261222",
    "results",
    "sem_deepsc_big",
    "bleu_vs_rho_snr.json",
)

_KEY_RE = re.compile(r"rho\s*=\s*([0-9]*\.?[0-9]+)\s*_snr\s*=\s*([0-9]*\.?[0-9]+)\s*dB")


# --------------------------------------------------------------------------
# 档位工具
# --------------------------------------------------------------------------
def rho_to_level(rho) -> np.ndarray:
    """把任意 rho∈(0,1] 四舍五入到最近的 RHO_LEVELS 档位，返回 int 索引。"""
    arr = np.asarray(rho, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("rho contains non-finite values")
    arr = np.clip(arr, RHO_LEVELS[0], RHO_LEVELS[-1])
    levels = np.asarray(RHO_LEVELS, dtype=float)
    return np.argmin(np.abs(arr[..., None] - levels), axis=-1).astype(np.int64)


def level_to_rho(level) -> np.ndarray:
    """level index (0..6) → rho 值（浮点）。"""
    arr = np.asarray(level)
    if not np.issubdtype(arr.dtype, np.integer):
        if not np.all(np.equal(np.mod(arr, 1.0), 0.0)):
            raise ValueError("rho level index must be integer 0..6")
    arr = arr.astype(np.int64)
    if np.any((arr < 0) | (arr >= len(RHO_LEVELS))):
        raise ValueError(f"rho level index out of range 0..{len(RHO_LEVELS) - 1}")
    return np.asarray(RHO_LEVELS, dtype=float)[arr]


def snap_rho(rho) -> np.ndarray:
    """任意 rho ∈ (0,1] → 最近档位的 rho 值（连续值离散化）。"""
    return level_to_rho(rho_to_level(rho))


def sinr_to_db(sinr) -> np.ndarray:
    """线性 SINR → dB（下限 -120 dB，避免 log(0)）。"""
    s = np.asarray(sinr, dtype=float)
    return 10.0 * np.log10(np.maximum(s, 1e-12))


# --------------------------------------------------------------------------
# 表对象
# --------------------------------------------------------------------------
class SemanticAccuracyTable:
    """A(rho, gamma_dB) 查表对象；meta 记录真实来源。"""

    def __init__(
        self,
        values: np.ndarray,
        rho_grid,
        snr_grid,
        meta: dict,
    ):
        self.values = np.asarray(values, dtype=float)  # (n_rho, n_snr)
        self.rho_grid = np.asarray(rho_grid, dtype=float)
        self.snr_grid = np.asarray(snr_grid, dtype=float)
        if self.values.shape != (self.rho_grid.size, self.snr_grid.size):
            raise ValueError(
                f"accuracy table shape {self.values.shape} != "
                f"({self.rho_grid.size}, {self.snr_grid.size})"
            )
        if not np.all(np.isfinite(self.values)):
            raise ValueError("accuracy table contains non-finite values")
        self.meta = dict(meta)

    # ---- 属性 ----
    @property
    def source(self) -> str:
        return str(self.meta.get("source", "unknown"))

    @property
    def is_fallback(self) -> bool:
        return bool(self.meta.get("fallback", False))

    @property
    def path(self) -> str:
        return str(self.meta.get("path", ""))

    @property
    def rho_levels(self):
        return tuple(float(x) for x in self.rho_grid)

    def as_dict(self) -> dict:
        return {
            "rho_levels_asc": [float(x) for x in self.rho_grid],
            "snr_grid_db": [float(x) for x in self.snr_grid],
            "values_bleu1": self.values.tolist(),
            "meta": dict(self.meta),
        }

    # ---- 查表 ----
    def _bilinear(self, rho_arr: np.ndarray, gamma_db_arr: np.ndarray) -> np.ndarray:
        rho = np.asarray(rho_arr, dtype=float)
        g = np.asarray(gamma_db_arr, dtype=float)
        rho_c = np.clip(rho, self.rho_grid[0], self.rho_grid[-1])
        g_c = np.clip(g, self.snr_grid[0], self.snr_grid[-1])
        i = np.clip(
            np.searchsorted(self.rho_grid, rho_c, side="right") - 1,
            0,
            max(self.rho_grid.size - 2, 0),
        )
        j = np.clip(
            np.searchsorted(self.snr_grid, g_c, side="right") - 1,
            0,
            max(self.snr_grid.size - 2, 0),
        )
        i1 = np.minimum(i + 1, self.rho_grid.size - 1)
        j1 = np.minimum(j + 1, self.snr_grid.size - 1)
        dr = self.rho_grid[i1] - self.rho_grid[i]
        dg = self.snr_grid[j1] - self.snr_grid[j]
        tr = np.where(dr > 0, (rho_c - self.rho_grid[i]) / np.maximum(dr, 1e-30), 0.0)
        tg = np.where(dg > 0, (g_c - self.snr_grid[j]) / np.maximum(dg, 1e-30), 0.0)
        v = self.values
        v00 = v[i, j]
        v01 = v[i, j1]
        v10 = v[i1, j]
        v11 = v[i1, j1]
        return (1.0 - tr) * ((1.0 - tg) * v00 + tg * v01) + tr * (
            (1.0 - tg) * v10 + tg * v11
        )

    def accuracy(self, rho, gamma_db) -> np.ndarray:
        """A(rho, gamma_dB)，支持标量/向量广播；rho 可为任意 (0,1]（线性插值）。"""
        rho_arr, g_arr = np.broadcast_arrays(
            np.asarray(rho, dtype=float), np.asarray(gamma_db, dtype=float)
        )
        out = self._bilinear(rho_arr, g_arr)
        # 数值保护：BLEU-1 落在 [0,1]
        return np.clip(out, 0.0, 1.0)

    def accuracy_levels(self, level, gamma_db) -> np.ndarray:
        """按离散 level index 直接查表（rho 维无需插值）。"""
        lv = np.asarray(level)
        level_to_rho(lv)  # validate indices
        rho = self.rho_grid[lv.astype(int)]
        return self.accuracy(rho, gamma_db)

    def row(self, rho) -> np.ndarray:
        """返回某 rho（四舍五入到档位）在 SNR 网格上的 BLEU-1 值。"""
        lv = int(np.argmin(np.abs(self.rho_grid - float(rho))))
        return self.values[lv].copy()


# --------------------------------------------------------------------------
# 加载
# --------------------------------------------------------------------------
def _parse_table_json(raw: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cells: dict[tuple[float, float], float] = {}
    if isinstance(raw, dict) and "values_bleu1" in raw and "rho_levels_asc" in raw:
        # 允许直接读取本模块导出的规范格式
        rhos = np.asarray(raw["rho_levels_asc"], dtype=float)
        snrs = np.asarray(raw["snr_grid_db"], dtype=float)
        return np.asarray(raw["values_bleu1"], dtype=float), rhos, snrs
    if not isinstance(raw, dict):
        raise ValueError(f"unexpected accuracy table type: {type(raw)}")
    for key, val in raw.items():
        m = _KEY_RE.search(str(key))
        if m is None:
            continue
        try:
            r = float(m.group(1))
            s = float(m.group(2))
            v = float(val)
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(r) and np.isfinite(s) and np.isfinite(v)):
            continue
        # rho 归并到最近的规范档位（键里写 1.000 / 0.850 等）
        r_snap = float(RHO_LEVELS[int(rho_to_level(r))])
        s_key = float(s)
        cells[(r_snap, s_key)] = v
    if not cells:
        raise ValueError("no 'rho=..._snr=...dB' entries parsed from accuracy table")
    rhos_used = sorted({k[0] for k in cells})
    snrs_used = sorted({k[1] for k in cells})
    missing = [
        (r, s) for r in rhos_used for s in snrs_used if (r, s) not in cells
    ]
    if missing:
        raise ValueError(f"accuracy table incomplete; missing cells: {missing[:10]}")
    vals = np.array(
        [[cells[(r, s)] for s in snrs_used] for r in rhos_used], dtype=float
    )
    return vals, np.asarray(rhos_used, dtype=float), np.asarray(snrs_used, dtype=float)


def _read_table_file(path: str, source: str, **extra) -> SemanticAccuracyTable:
    st = os.stat(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    vals, rhos, snrs = _parse_table_json(raw)
    meta = {
        "source": source,
        "fallback": source == "old_archive_fallback",
        "path": path,
        "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
        "mtime_ns": int(st.st_mtime_ns),
        "size_bytes": int(st.st_size),
        "n_entries": int(vals.size),
        "n_rho": int(len(rhos)),
        "n_snr": int(len(snrs)),
        "value_name": "BLEU-1",
        "rho_levels_asc": [float(x) for x in rhos],
        "snr_grid_db": [float(x) for x in snrs],
        "interp": f"bilinear; snr_db clipped to [{snrs[0]}, {snrs[-1]}]",
    }
    meta.update(extra)
    return SemanticAccuracyTable(vals, rhos, snrs, meta)


_CACHE: dict = {}


def resolve_table_paths(path: str | None = None, archive_path: str | None = None):
    new_path = os.path.abspath(path) if path else DEFAULT_NEW_TABLE_PATH
    arc_path = os.path.abspath(archive_path) if archive_path else DEFAULT_ARCHIVE_TABLE_PATH
    return new_path, arc_path


def load_accuracy_table(
    path: str | None = None,
    archive_path: str | None = None,
    allow_fallback: bool = True,
    force_reload: bool = False,
) -> SemanticAccuracyTable:
    """加载真实语义精度表：新表优先，缺失时回退旧归档（meta 明确标记）。

    缓存键包含选中文件路径 + mtime_ns + size；新表文件一经生成，下一次调用
    会自动检测并切换（无需改代码）。
    """
    new_path, arc_path = resolve_table_paths(path, archive_path)
    if os.path.isfile(new_path):
        chosen, source = new_path, "new_v2x_domain"
        fallback = False
    elif allow_fallback and os.path.isfile(arc_path):
        chosen, source = arc_path, "old_archive_fallback"
        fallback = True
    else:
        raise FileNotFoundError(
            "Semantic accuracy table not found. new=%r exists=%s; archive=%r exists=%s; "
            "allow_fallback=%s"
            % (new_path, os.path.isfile(new_path), arc_path, os.path.isfile(arc_path), allow_fallback)
        )
    st = os.stat(chosen)
    key = (new_path, arc_path, allow_fallback, chosen, int(st.st_mtime_ns), int(st.st_size))
    if not force_reload and _CACHE.get("key") == key:
        return _CACHE["table"]
    table = _read_table_file(
        chosen,
        source=source,
        fallback=fallback,
        requested_new_path=new_path,
        archive_path=arc_path,
        new_table_exists=os.path.isfile(new_path),
        allow_fallback=bool(allow_fallback),
        note=(
            "Using OLD ARCHIVE accuracy table as temporary fallback; retrained new table "
            "will be picked up automatically once it exists."
            if fallback
            else "Using retrained v2x_domain accuracy table."
        ),
    )
    _CACHE.clear()
    _CACHE.update({"key": key, "table": table})
    return table


def clear_accuracy_cache():
    _CACHE.clear()


__all__ = [
    "RHO_LEVELS",
    "SNR_GRID_DB",
    "DEFAULT_NEW_TABLE_PATH",
    "DEFAULT_ARCHIVE_TABLE_PATH",
    "SemanticAccuracyTable",
    "rho_to_level",
    "level_to_rho",
    "snap_rho",
    "sinr_to_db",
    "load_accuracy_table",
    "resolve_table_paths",
    "clear_accuracy_cache",
]
