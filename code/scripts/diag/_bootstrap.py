# -*- coding: utf-8 -*-
"""诊断脚本公共入口：把 code/ 根目录放进 sys.path，并把工作目录切过去。

scripts/diag/*.py 比 scripts/*.py 深一层，原先的
`dirname(dirname(abspath(__file__)))` 会指到 code/scripts（没有 src/），
`os.getcwd()` 又依赖从哪启动。统一用本模块，任何位置启动都能跑。
"""
import os
import sys

CODE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)
os.chdir(CODE_ROOT)
