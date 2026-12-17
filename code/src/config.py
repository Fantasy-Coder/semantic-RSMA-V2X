"""
=====================================================================
  config.py —— 读取与合并配置文件
---------------------------------------------------------------------
  作用：把 configs/default.yaml 读成 Python 字典，支持用 --set 在命令行
        临时覆盖某个字段（方便做扫参实验，不用改文件）。

  示例：
      python scripts/train.py --set scenario.car_speed_max_kmh=100
      python scripts/train.py --set rl.algo=random
=====================================================================
"""
from __future__ import annotations

import argparse
import copy
import os
from typing import Any, Dict

import yaml

# code/ 的绝对路径（本文件位于 code/src/ 下，往上一级就是 code/）
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def config_path(name: str = "configs/default.yaml") -> str:
    """把相对 code/ 的路径转成绝对路径。"""
    if os.path.isabs(name):
        return name
    return os.path.join(CODE_DIR, name)


def load_config(path: str = "configs/default.yaml", overrides: list[str] | None = None) -> Dict[str, Any]:
    """读取 YAML 配置，并应用 overrides（形如 "a.b=3"）。"""
    with open(config_path(path), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if overrides:
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"覆盖参数格式应为 key=value，收到：{item}")
            key, val = item.split("=", 1)
            keys = key.strip().split(".")
            node = cfg
            for k in keys[:-1]:
                if k not in node:
                    node[k] = {}
                node = node[k]
            node[keys[-1]] = _parse_value(val.strip())
    return cfg


def _parse_value(val: str) -> Any:
    """把命令行里的字符串自动转成 int / float / bool / list / str。"""
    low = val.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    # 列表写法：[3,5,8]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_value(v.strip()) for v in inner.split(",")]
    for cast in (int, float):
        try:
            return cast(val)
        except ValueError:
            pass
    return val


def deep_update(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    """递归地把 patch 合并进 base（不修改原始 base）。"""
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """给各个脚本统一添加 --cfg 与 --set 参数。"""
    parser.add_argument("--cfg", default="configs/default.yaml", help="配置文件路径（相对 code/）")
    parser.add_argument(
        "--set", dest="overrides", nargs="*", default=[],
        help="临时覆盖配置，例如：--set scenario.car_speed_max_kmh=100 rl.total_steps=4000",
    )
    return parser


def get_parser(desc: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=desc)
    return add_common_args(parser)


def build_cfg_from_args(args) -> Dict[str, Any]:
    return load_config(args.cfg, args.overrides)


def results_dir(cfg: Dict[str, Any], tag: str = "") -> str:
    """结果统一放在 code/results/<tag>/ 下，tag 为空则用 results/new。"""
    tag = tag or "misc"
    p = os.path.join(CODE_DIR, "results", tag)
    os.makedirs(p, exist_ok=True)
    return p
