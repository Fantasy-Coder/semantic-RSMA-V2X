# -*- coding: utf-8 -*-
"""把 paper/论文初稿-Zhao口径.md 转成 docx（复用 md2docx 的排版函数，不改旧稿）。"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import md2docx
ROOT = os.path.dirname(os.path.dirname(HERE))
md2docx.SRC = os.path.join(ROOT, "paper", "论文初稿-Zhao口径.md")
md2docx.DST = os.path.join(ROOT, "paper", "论文初稿-Zhao口径.docx")
md2docx.build()