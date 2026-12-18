# -*- coding: utf-8 -*-
"""把 paper/论文初稿.md 转成 paper/论文初稿.docx。

版式参照山西大学开题报告：A4、上下 2.54 cm、左右 3.175 cm、正文 10.5 pt 宋体、1.5 倍行距。
支持：# 标题 / ## 二三级标题 / 段落 / **加粗** / `行内代码` / ```代码块``` /
无序与有序列表 / 表格（首行为表头、次行为分隔、其余为数据）/ 引用块 / 分隔线 /
插图（`![图题](相对路径)`，居中，图题 9 pt）。
"""
import os
import re
import sys
from pathlib import Path

from PIL import Image

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

# 路径锚定在本文件上：tools/ → code/ → 仓库根，仓库迁移不用改这里
_PAPER_DIR = Path(__file__).resolve().parents[2] / "paper"
SRC = str(_PAPER_DIR / "论文初稿.md")
DST = str(_PAPER_DIR / "论文初稿.docx")

BODY_CN = "宋体"
BODY_EN = "Times New Roman"
HEAD_CN = "黑体"
CODE_FONT = "Consolas"
BODY_SIZE = Pt(10.5)


def set_run_font(run, cn=BODY_CN, en=BODY_EN, size=BODY_SIZE, bold=None, color=None):
    run.font.name = en
    run.font.size = size
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), en)
    rfonts.set(qn("w:hAnsi"), en)
    rfonts.set(qn("w:eastAsia"), cn)


def add_rich(par, text, size=BODY_SIZE, base_bold=False, cn=BODY_CN, en=BODY_EN):
    """解析 **粗体** 与 `代码`，逐段写入 run。"""
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            r = par.add_run(tok[2:-2])
            set_run_font(r, cn=cn, en=en, size=size, bold=True)
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            r = par.add_run(tok[1:-1])
            set_run_font(r, cn=cn, en=CODE_FONT, size=Pt(size.pt - 0.5), bold=base_bold)
        else:
            r = par.add_run(tok)
            set_run_font(r, cn=cn, en=en, size=size, bold=base_bold or None)


def body_format(par, indent_chars=2, space_before=0, space_after=0):
    pf = par.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if indent_chars:
        pf.first_line_indent = Pt(BODY_SIZE.pt * indent_chars)
    return par


def shade(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def split_row(line):
    cells = line.strip().strip("|").split("|")
    return [c.strip() for c in cells]


IMG_MAX_W = Cm(14.6)  # 版心宽度 21 - 3.175×2 = 14.65 cm，留一点余量
IMG_MAX_H = Cm(17.0)  # 竖向留到能塞进一页（版心高 29.7 - 2.54×2 = 24.6 cm，扣掉图题与前后距）


def add_image(doc, line):
    """```![图题](相对路径)``` 或单独一行的 ```![图题](相对路径)``` → 居中插图 + 图题。

    图片先按版心宽度等比缩放；若缩放后高度超过 IMG_MAX_H，改用高度约束。
    路径以 md 文件所在目录为基准。
    """
    m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", line)
    if not m:
        return False
    caption, rel = m.group(1).strip(), m.group(2).strip()
    path = rel if os.path.isabs(rel) else os.path.normpath(os.path.join(os.path.dirname(SRC), rel))
    if not os.path.exists(path):
        raise FileNotFoundError(f"插图不存在：{path}")

    p = doc.add_paragraph()
    body_format(p, indent_chars=0, space_before=6, space_after=2)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    # 宽高比从像素尺寸读，避免二次打开图片
    w_px, h_px = Image.open(path).size
    if h_px / w_px * 14.6 > 17.0:
        p.add_run().add_picture(path, height=IMG_MAX_H)
    else:
        p.add_run().add_picture(path, width=IMG_MAX_W)

    if caption:
        cp = doc.add_paragraph()
        body_format(cp, indent_chars=0, space_before=0, space_after=8)
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        # 图题按惯例用 9 pt 宋体，与表格正文同号
        add_rich(cp, caption, size=Pt(9))
    return True


def build():
    md = open(SRC, encoding="utf-8").read().replace("\ufeff", "")
    lines = md.split("\n")

    doc = Document()

    # ---- 页面 ----
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin = sec.right_margin = Cm(3.175)

    # ---- 正文样式 ----
    normal = doc.styles["Normal"]
    normal.font.name = BODY_EN
    normal.font.size = BODY_SIZE
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_CN)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)

    # ---- 页码（页脚居中）----
    footer_par = sec.footer.paragraphs[0]
    footer_par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    inner = OxmlElement("w:r")
    inner_run = footer_par.add_run()
    set_run_font(inner_run, size=Pt(9))
    inner_run._element.addnext(fld)

    i, n = 0, len(lines)
    in_code = False
    code_buf = []
    meta_block_done = False

    while i < n:
        raw = lines[i]
        line = raw.rstrip()
        stripped = line.strip()

        # ---- 代码块 ----
        if stripped.startswith("```"):
            if not in_code:
                in_code, code_buf = True, []
            else:
                in_code = False
                for cl in code_buf:
                    p = doc.add_paragraph()
                    body_format(p, indent_chars=0, space_before=0, space_after=0)
                    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    r = p.add_run(cl if cl else " ")
                    set_run_font(r, cn=BODY_CN, en=CODE_FONT, size=Pt(9.5))
                # 代码块后补一个空段，避免与后文粘连
                body_format(doc.add_paragraph(), indent_chars=0)
            i += 1
            continue
        if in_code:
            code_buf.append(raw.rstrip("\r"))
            i += 1
            continue

        # ---- 空行 ----
        if not stripped:
            i += 1
            continue

        # ---- 分隔线 ----
        if re.fullmatch(r"(-{3,}|\*{3,})", stripped):
            i += 1
            continue

        # ---- 标题 ----
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            level, title = len(m.group(1)), m.group(2).strip()
            title = re.sub(r"\*\*|`", "", title)
            if level == 1 and not meta_block_done and i < 12:
                # 文档主标题：三号黑体居中
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                body_format(p, indent_chars=0, space_before=6, space_after=6)
                add_rich(p, title, size=Pt(16), cn=HEAD_CN, en=BODY_EN)
            elif level == 1:
                p = doc.add_paragraph()
                body_format(p, indent_chars=0, space_before=12, space_after=6)
                add_rich(p, title, size=Pt(14), cn=HEAD_CN)
            elif level == 2:
                p = doc.add_paragraph()
                body_format(p, indent_chars=0, space_before=6, space_after=3)
                add_rich(p, title, size=Pt(12), cn=HEAD_CN)
            else:
                p = doc.add_paragraph()
                body_format(p, indent_chars=0, space_before=3, space_after=0)
                add_rich(p, title, size=BODY_SIZE, cn=HEAD_CN)
            i += 1
            continue

        # ---- 表格 ----
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            header = split_row(stripped)
            rows = []
            j = i + 2
            while j < n and lines[j].strip().startswith("|"):
                rows.append(split_row(lines[j].strip()))
                j += 1
            cols = len(header)
            tbl = doc.add_table(rows=1 + len(rows), cols=cols)
            tbl.style = "Table Grid"
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = True
            for c, txt in enumerate(header):
                cell = tbl.rows[0].cells[c]
                par = cell.paragraphs[0]
                body_format(par, indent_chars=0)
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_rich(par, txt, size=Pt(9), base_bold=True)
                shade(cell, "F2F2F2")
            for r, row in enumerate(rows, start=1):
                row = (row + [""] * cols)[:cols]
                for c, txt in enumerate(row):
                    par = tbl.rows[r].cells[c].paragraphs[0]
                    body_format(par, indent_chars=0)
                    add_rich(par, txt, size=Pt(9))
            body_format(doc.add_paragraph(), indent_chars=0)
            i = j
            continue

        # ---- 引用 ----
        if stripped.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            text = " ".join(x for x in buf if x)
            p = doc.add_paragraph()
            body_format(p, indent_chars=0, space_before=3, space_after=3)
            p.paragraph_format.left_indent = Pt(BODY_SIZE.pt * 1)
            add_rich(p, text, size=Pt(9.5), cn="楷体")
            continue

        # ---- 无序列 ----
        m = re.match(r"^([-*+])\s+(.*)$", stripped)
        if m:
            p = doc.add_paragraph()
            body_format(p, indent_chars=0)
            p.paragraph_format.left_indent = Pt(BODY_SIZE.pt * 2)
            p.paragraph_format.first_line_indent = Pt(-BODY_SIZE.pt)
            add_rich(p, "• " + m.group(2))
            i += 1
            continue

        # ---- 有序列 ----
        m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m:
            p = doc.add_paragraph()
            body_format(p, indent_chars=0)
            p.paragraph_format.left_indent = Pt(BODY_SIZE.pt * 2)
            p.paragraph_format.first_line_indent = Pt(-BODY_SIZE.pt)
            add_rich(p, f"{m.group(1)}. {m.group(2)}")
            i += 1
            continue

        # ---- 插图 ----
        if stripped.startswith("!["):
            if not add_image(doc, stripped):
                raise ValueError(f"插图语法无法解析：{stripped}")
            i += 1
            continue

        # ---- 普通段落 ----
        p = doc.add_paragraph()
        body_format(p)
        add_rich(p, stripped)
        if i > 10:
            meta_block_done = True
        i += 1

    doc.save(DST)
    print("saved:", DST)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build()
