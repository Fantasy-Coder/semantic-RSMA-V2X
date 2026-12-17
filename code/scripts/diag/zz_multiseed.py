"""------------------------------------------------------------
多 seed DDPG-BC 训练 + 批量 bench，一步到位。

动机：单次训练的结果跨随机种子波动很大（zz_gamma.py 里 gamma=0.9/0.99 的差
别就不稳定），必须先看"同配置不同种子"的分布，才能判断某个改动是真的有增益
还是噪声。本脚本把 train + dd_bench 串起来，每种配置跑 n 个训练种子，
全部用同一批判测种子（2000–2003）。

用法：
  python scripts/diag/zz_multiseed.py --tag w30 --n 3 --set rl.ddpg_utd=3
参数 --set 与 train.py 相同，会透传（YAML 段名同样写全，如 rl.ddpg_utd）。
------------------------------------------------------------
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import argparse

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
BC = "results/dd_sca_bc1/sca_bc_K8_v50.npz"


def run(cmd):
    p = subprocess.run(cmd, cwd=CODE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        print(p.stdout[-3000:])
        print(p.stderr[-3000:])
        raise SystemExit(f"命令失败: {' '.join(cmd)}")
    return p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=3, help="训练种子数（0..n-1）")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bc-steps", type=int, default=800)
    ap.add_argument("--no-bc", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="透传给 train.py 的 --set")
    a = ap.parse_args()

    for s in range(a.n):
        tag = f"{a.tag}_s{s}"
        print(f"=== 训练 {tag} ===", flush=True)
        cmd = [PY, "scripts/train.py", "--algo", "ddpg", "--K", str(a.K),
               "--seed", str(s), "--tag", tag, "--no-eval",
               "--set", f"rl.total_steps={a.steps}", *a.set]
        if not a.no_bc:
            cmd += ["--bc-data", BC, "--bc-steps", str(a.bc_steps)]
        out = run(cmd)
        tail = [l for l in out.strip().splitlines() if "DDPG]" in l][-1:]
        print("   ", tail[0] if tail else out.strip().splitlines()[-1], flush=True)

        print(f"=== 评测 {tag} ===", flush=True)
        run([PY, "scripts/dd_bench.py", "--ckpt", f"checkpoints/{tag}/agent.pt",
             "--K", str(a.K), "--seeds", "4", "--steps", "100", "--tag", f"{tag}_bench"])
    print("全部完成", flush=True)


if __name__ == "__main__":
    main()
