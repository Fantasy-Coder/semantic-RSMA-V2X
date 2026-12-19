import io
lines = io.open(r"E:\Graduation_project\mid-term\docs\论文-第3-6章-V2X-LOS.md", encoding="utf-8").read().splitlines()
for n in [648, 650, 652, 656, 684, 696, 699, 701]:
    print("=== L%d ===" % n)
    print(lines[n-1])
    print()