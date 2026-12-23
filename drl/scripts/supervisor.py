# -*- coding: utf-8 -*-
"""supervisor.py —— 训练看门狗（只用标准库，独立于训练环境）。

协议（用户指定）：
  · 每 15 分钟在 logs/supervisor.log 写一条心跳（附 train_log.csv 最新行）；
  · 训练进程异常退出（rc≠0）：带 checkpoint 自动重启（--resume）；
  · 连续 5 次"快速失败"（启动后 120 秒内死亡）：静默 15 分钟再试；
  · 到 --deadline（默认 2026-12-22 11:00）后终止训练并退出；
  · 正常结束（rc=0）视为完成，直接退出。

用法（在 drl/ 下）：
    ..\envs\rsma_sem\python.exe scripts\supervisor.py --run main --deadline "2026-12-22 11:00"
    可选：--train-extra "--cfg configs\\drl_cell_k025.yaml"
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

DR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # drl/
ROOT = os.path.dirname(DR)  # project-main
PY = os.path.join(ROOT, "envs", "rsma_sem", "python.exe")
TRAIN = os.path.join(DR, "scripts", "train.py")
LOGS = os.path.join(DR, "logs")
os.makedirs(LOGS, exist_ok=True)
SUP_LOG = os.path.join(LOGS, "supervisor.log")


def log(msg: str):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(SUP_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def tail_train_line(run_dir: str):
    csv = os.path.join(run_dir, "train_log.csv")
    if not os.path.exists(csv):
        return "(train_log.csv 尚未生成)"
    try:
        with open(csv, "r", encoding="utf-8") as f:
            lines = [ln.rstrip("\n") for ln in f if ln.strip()]
        return lines[-1] if lines else "(空)"
    except OSError as e:
        return f"(读取失败: {e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main", help="runs/ 下的 run 目录名")
    ap.add_argument(
        "--deadline",
        default="2026-12-22 11:00",
        help="硬截止（本地时间 YYYY-MM-DD HH:MM）",
    )
    ap.add_argument("--train-extra", default="", help="透传给 train.py 的额外参数")
    ap.add_argument("--quick-fail-s", type=float, default=120.0)
    ap.add_argument("--max-quick-fails", type=int, default=5)
    ap.add_argument("--rest-s", type=float, default=900.0)
    ap.add_argument("--poll-s", type=float, default=60.0)
    args = ap.parse_args()

    deadline = datetime.strptime(args.deadline, "%Y-%m-%d %H:%M")
    run_dir = os.path.join(DR, "runs", args.run)
    os.makedirs(run_dir, exist_ok=True)
    stdout_log = open(os.path.join(LOGS, f"train_stdout_{args.run}.log"), "ab")

    log(
        f"supervisor 启动：run={args.run} deadline={deadline} "
        f"py={PY} extra={args.train_extra!r}"
    )
    proc = None
    started = None
    quick = 0
    last_hb = time.time()
    while True:
        now = datetime.now()
        if now >= deadline:
            if proc is not None and proc.poll() is None:
                log("deadline 到达，终止训练进程")
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
            log("supervisor 退出（deadline）")
            break
        if proc is not None and proc.poll() is not None:
            rc = proc.returncode
            ran = time.time() - started
            log(f"train 退出 rc={rc}（运行 {ran:.0f}s）")
            if rc == 0:
                log("训练正常完成，supervisor 退出")
                break
            quick = quick + 1 if ran < args.quick_fail_s else 0
            log(f"quick_fails={quick}/{args.max_quick_fails}")
            proc = None
        if proc is None:
            if quick >= args.max_quick_fails:
                log(f"连续 {quick} 次快速失败 → 静默 {args.rest_s:.0f}s 后重试")
                time.sleep(args.rest_s)
                quick = 0
                continue
            resume = os.path.exists(os.path.join(run_dir, "ckpt_latest.pt"))
            cmd = [PY, TRAIN, "--out", args.run]
            if resume:
                cmd.append("--resume")
            if args.train_extra:
                cmd.extend(args.train_extra.split())
            log(f"拉起训练（resume={resume}）：{' '.join(cmd)}")
            proc = subprocess.Popen(
                cmd, cwd=DR, stdout=stdout_log, stderr=subprocess.STDOUT
            )
            started = time.time()
        if time.time() - last_hb >= 900.0:
            log(f"心跳：{tail_train_line(run_dir)}")
            last_hb = time.time()
        time.sleep(args.poll_s)
    stdout_log.close()
    sys.exit(0)


if __name__ == "__main__":
    main()
