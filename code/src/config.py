"""YAML configuration loading, dotted overrides, and shared command-line arguments."""

from __future__ import annotations
import argparse
import copy
import os
from typing import Any, Dict
import yaml

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def config_path(name: str = "configs/default.yaml") -> str:
    """Resolve a path relative to the code root."""
    if os.path.isabs(name):
        return name
    return os.path.join(CODE_DIR, name)


def load_config(
    path: str = "configs/default.yaml", overrides: list[str] | None = None
) -> Dict[str, Any]:
    """Load a YAML configuration and apply dotted overrides."""
    with open(config_path(path), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"Expected key=value override, got: {item}")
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
    """Parse a command-line override into a basic Python value."""
    low = val.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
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
    """Recursively merge a patch mapping into a copy of base."""
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add shared --cfg and --set options to an ArgumentParser."""
    parser.add_argument(
        "--cfg",
        default="configs/default.yaml",
        help="Path to the YAML configuration, relative to code/",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        nargs="*",
        default=[],
        help="Override config entries, e.g. --set scenario.car_speed_max_kmh=100",
    )
    return parser


def get_parser(desc: str) -> argparse.ArgumentParser:
    """Create the shared argument parser."""
    parser = argparse.ArgumentParser(description=desc)
    return add_common_args(parser)


def build_cfg_from_args(args) -> Dict[str, Any]:
    """Build a configuration dictionary from parsed CLI arguments."""
    return load_config(args.cfg, args.overrides)


def results_dir(cfg: Dict[str, Any], tag: str = "") -> str:
    """Return the output directory for a result tag."""
    tag = tag or "misc"
    p = os.path.join(CODE_DIR, "results", tag)
    os.makedirs(p, exist_ok=True)
    return p
