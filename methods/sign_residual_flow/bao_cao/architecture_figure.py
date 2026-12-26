"""Architecture of the reported method: what comes from V23 (grey) and what is new (blue).   usage: python architecture_figure.py"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

NEW, OLD = ("#e3edfd", "#257de0"), ("#f3f3f1", "#8a8a86")
fig, ax = plt.subplots(figsize=(15, 6.5), dpi=170)
ax.set(xlim=(0, 150), ylim=(2, 66))
ax.axis("off")


def box(x, y, w, h, title, text, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=kind[0], ec=kind[1], lw=1.6))
    ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top", fontsize=11.5, weight="bold", color="#1b1b1a")
    ax.text(x + w / 2, y + h - 6.0, text, ha="center", va="top", fontsize=9.6, color="#3a3a38", linespacing=1.45)


def arrow(a, b, text="", at=None, bend=0.0, kind="#55554f"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, lw=1.6, color=kind, connectionstyle=f"arc3,rad={bend}", shrinkA=0, shrinkB=0))
    if text:
        ax.text(*at, text, fontsize=9.2, color="#3a3a38", ha="center", va="center", linespacing=1.35)


box(1, 47, 23, 17, "Câu văn", "“Mẹ đi công tác,\nbà chăm chúng tôi”\n(không dùng gloss)", OLD)
box(1, 19, 23, 19, "Dãy ký hiệu", "đoán từ câu văn:\nmẹ · công việc ·\nchúng tôi · ăn · bà", NEW)
box(33, 42, 27, 22, "Qwen3 đọc một lượt", "[câu văn | dãy ký hiệu]\n→ độ dài clip\n→ thời lượng mỗi ký hiệu\n→ trạng thái mỗi ký hiệu", NEW)
box(33, 12, 27, 23, "Mẫu ký hiệu", "trung bình các lần ký trong\ntập train, 6 pha; trải ra\ntheo thời lượng vừa đoán\n+ 0,3 × nhiễu mượt", NEW)
box(69, 42, 25, 22, "Neo theo ký hiệu", "mỗi token chuyển động\nbiết nó thuộc ký hiệu nào\nvà đang ở đoạn nào\ncủa ký hiệu đó", NEW)
box(69, 12, 25, 23, "Qwen3, 6 bước flow", "từ thô tới mịn, như V23\n\nmới: kết quả =\nmẫu + phần sửa", OLD)
box(103, 12, 20, 23, "Bộ giải mã", "latent 128 chiều\n→ tư thế SMPL-X\ntừng khung hình", OLD)
box(128, 12, 21, 23, "Chuyển động 3D", "thân, cánh tay,\nhai bàn tay, mặt", OLD)
arrow((12.5, 47), (12.5, 38))
arrow((24, 55), (33, 55))
arrow((24, 32), (33, 46), bend=-0.1)
arrow((24, 25), (33, 25))
arrow((46.5, 42), (46.5, 35), "thời lượng", (52.3, 38.5))
arrow((60, 54), (69, 54))
arrow((60, 23.5), (69, 23.5), "điểm\nxuất phát", (64.4, 28.3))
arrow((81.5, 42), (81.5, 35))
arrow((94, 23.5), (103, 23.5))
arrow((123, 23.5), (128, 23.5))
arrow((113, 12), (81.5, 12), "phản hồi 3D: sau mỗi bước, mạng nhìn lại tư thế vừa sinh (như V23)", (97, 5.2), bend=-0.22)
for x, k, t in ((103, NEW, "phần mới thêm vào"), (103, OLD, "giữ từ V23")):
    y = 57 if k is NEW else 51
    ax.add_patch(FancyBboxPatch((x, y), 4, 3, boxstyle="round,pad=0,rounding_size=0.6", fc=k[0], ec=k[1], lw=1.6))
    ax.text(x + 5.5, y + 1.5, t, fontsize=10.5, va="center", color="#1b1b1a")
fig.savefig(Path(__file__).parent / "figures/kien_truc.png", bbox_inches="tight", facecolor="white")
