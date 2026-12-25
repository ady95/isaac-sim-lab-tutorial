"""03-4: joint_drive.py가 남긴 damping.csv를 그래프로 그립니다 (GPU 불필요, matplotlib 필요).

    python plot_damping.py
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--csv", type=Path, default=Path("outputs/joint_drive/damping.csv"))
parser.add_argument("--out", type=Path, default=Path("outputs/joint_drive/damping.png"))
args = parser.parse_args()

installed = {font.name for font in font_manager.fontManager.ttflist}
for korean in ("Malgun Gothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"):
    if korean in installed:
        plt.rcParams["font.family"] = korean
        break
plt.rcParams["axes.unicode_minus"] = False
INK, MUTED = "#191919", "#666666"

tracks = {}
with open(args.csv, encoding="utf8") as f:
    for row in csv.DictReader(f):
        tracks.setdefault(float(row["damping"]), []).append((float(row["time_s"]), float(row["angle_deg"])))

fig, axes = plt.subplots(1, len(tracks), figsize=(10, 3.2), sharey=True, dpi=160)
notes = ["출렁임이 오래감", "조금 지나침", "지나침 없이 빠름", "느림"]
for ax, (damping, track), note in zip(axes, tracks.items(), notes):
    t, q = zip(*[(t, q) for t, q in track if t <= 1.5])
    ax.axhline(5.0, color=MUTED, lw=1, ls="--")
    ax.plot(t, q, color="#257de0", lw=2)
    ax.set_title(f"감쇠 {damping:.0f}\n{note}", fontsize=11, color=INK)
    ax.set_xlabel("시간 (초)", color=MUTED)
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.set_ylim(0, 10)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
axes[0].set_ylabel("어깨 각도 (도)", color=MUTED)
axes[-1].text(1.5, 5.15, "목표 5도", ha="right", va="bottom", fontsize=9, color=MUTED)
fig.tight_layout()
args.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out)
print(f"저장 위치: {args.out}")
