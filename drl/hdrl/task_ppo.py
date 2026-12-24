"""Atomic checkpoint and log writes."""
import os
import time
import torch

def atomic_torch_save(obj, path: str, retries: int = 5) -> None:
    """同目录临时文件 + fsync + os.replace 原子替换（Windows 权限瞬时占用重试）。"""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = os.path.join(
        directory,
        f".{os.path.basename(path)}.tmp.{os.getpid()}.{time.time_ns()}",
    )
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        last_err = None
        for attempt in range(max(1, int(retries))):
            try:
                os.replace(tmp, path)
                last_err = None
                break
            except PermissionError as e:  # 杀毒/索引器瞬时占用
                last_err = e
                time.sleep(0.05 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        # 仅清理本次调用产生的临时文件；正常 replace 后 tmp 已不存在
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def atomic_write_text(text: str, path: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = os.path.join(
        directory,
        f".{os.path.basename(path)}.tmp.{os.getpid()}.{time.time_ns()}",
    )
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
