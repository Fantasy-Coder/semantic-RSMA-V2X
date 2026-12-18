import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import md2docx
ROOT = os.path.dirname(os.path.dirname(HERE))
md2docx.SRC = os.path.join(ROOT, "paper", "论文初稿-V2X-LOS.md")
md2docx.DST = os.path.join(ROOT, "paper", "论文初稿-V2X-LOS.docx")
md2docx.build()