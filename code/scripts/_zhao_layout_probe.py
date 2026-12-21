# -*- coding: utf-8 -*-
"""准确提取 Zhao 2025 每张结果图的几何/曲线/数据点信息(按左右栏分开聚类)。"""
import re
import fitz
from collections import Counter

PDF = r"E:\Zotero_Files\语义通信-RSMA-V2X-LLM-DRL\semantic\Other\Zhao 等 - 2025 - Compression Ratio Allocation for Probabilistic Semantic Communication With RSMA.pdf"
doc = fitz.open(PDF)
COLORS = {"#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#A2142F"}


def hexc(c):
    if not c:
        return None
    return "#%02X%02X%02X" % tuple(int(round(255 * x)) for x in c)


for pno in (10, 11):
    page = doc[pno]
    W = page.rect.width
    print("\n================= PDF page", pno + 1, " width", W)
    # caption y positions in each column
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            txt = "".join(sp["text"] for sp in ln.get("spans", [])).strip()
            if re.match(r"^Fig\.\s*\d+", txt) or "vs." in txt and len(txt) < 100:
                print("   caption text y=%.1f x=%.1f: %s" % (ln["bbox"][1], ln["bbox"][0], txt[:90]))

    # collect colored curve drawings per column
    for side, (xmin, xmax) in [("LEFT", (0, W / 2)), ("RIGHT", (W / 2, W))]:
        ds = []
        for d in page.get_drawings():
            col = hexc(d.get("color"))
            if col in COLORS and d["rect"].x0 < xmax and d["rect"].x1 > xmin:
                ds.append((d["rect"], col, d))
        if not ds:
            continue
        # cluster by y with gap threshold 20pt
        ds.sort(key=lambda t: t[0].y0)
        clusters = []
        for r, col, d in ds:
            if clusters and r.y0 <= max(t[0].y1 for t in clusters[-1]) + 25:
                clusters[-1].append((r, col, d))
            else:
                clusters.append([(r, col, d)])
        for ci, cl in enumerate(clusters):
            rs = [t[0] for t in cl]
            x0, y0 = min(r.x0 for r in rs), min(r.y0 for r in rs)
            x1, y1 = max(r.x1 for r in rs), max(r.y1 for r in rs)
            print("\n  [%s cluster %d] bbox x[%.1f,%.1f] y[%.1f,%.1f] => %.2f x %.2f in aspect %.2f"
                  % (side, ci, x0, x1, y0, y1, (x1 - x0) / 72, (y1 - y0) / 72, (x1 - x0) / (y1 - y0)))
            print("     colors:", Counter(t[1] for t in cl).most_common())
            print("     widths:", Counter(round(float(t[2].get("width") or 0), 2) for t in cl).most_common())
            # classify small rects as markers
            for col in sorted(set(t[1] for t in cl)):
                ds2 = [t for t in cl if t[1] == col]
                small = [t for t in ds2 if t[0].width <= 8 and t[0].height <= 8]
                big = [t for t in ds2 if t[0].width > 8 or t[0].height > 8]
                # count vertices of big paths
                nverts = sum(len(t[2]["items"]) for t in big)
                print("       %s: total_drawings=%d big=%d small(markers?)=%d big_vertices=%d"
                      % (col, len(ds2), len(big), len(small), nverts))
                # sample item types
                types = Counter(it[0] for t in big for it in t[2]["items"])
                print("         big item types:", types.most_common(5))
                # sample path x coordinate distinct count for biggest big path
                if big:
                    tbig = max(big, key=lambda t: len(t[2]["items"]))
                    pts = []
                    for it in tbig[2]["items"]:
                        if it[0] == "l":
                            pts.append((it[1].x, it[1].y)); pts.append((it[2].x, it[2].y))
                        elif it[0] == "c":
                            pts.append((it[1].x, it[1].y)); pts.append((it[4].x, it[4].y))
                        elif it[0] == "re":
                            pass
                    xs = sorted(set(round(p[0], 1) for p in pts))
                    print("         biggest path items=%d sample_vertices=%d distinct_x~%d" % (len(tbig[2]["items"]), len(pts), len(xs)))
doc.close()
