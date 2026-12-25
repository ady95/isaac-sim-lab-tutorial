"""03-5: sensors.py의 결과(색 영상, 깊이 영상, 라이다 점)를 한 장으로 모읍니다 (GPU 불필요, matplotlib 필요).

    python plot_sensors.py
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--dir", type=Path, default=Path("outputs/sensors"))
args = parser.parse_args()

installed = {font.name for font in font_manager.fontManager.ttflist}
for korean in ("Malgun Gothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"):
    if korean in installed:
        plt.rcParams["font.family"] = korean
        break
plt.rcParams["axes.unicode_minus"] = False
INK, MUTED = "#191919", "#666666"

with open(args.dir / "lidar.csv", encoding="utf8") as f:
    points = [(float(r["x_m"]), float(r["y_m"])) for r in csv.DictReader(f)]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), dpi=160, width_ratios=[4, 4, 3.2], layout="constrained")
axes[0].imshow(plt.imread(args.dir / "rgb.png"))
axes[0].set_title("카메라: 색", color=INK)
axes[1].imshow(plt.imread(args.dir / "depth.png"), cmap="gray")
axes[1].set_title("카메라: 거리 (가까울수록 밝음)", color=INK)
for ax in axes[:2]:
    ax.axis("off")
ax = axes[2]
ax.scatter([-y for _, y in points], [x for x, _ in points], s=2, color="#257de0", linewidths=0)
ax.scatter([0], [0], s=50, marker="^", color=INK)
ax.text(0.2, -0.05, "센서", va="center", fontsize=9, color=INK)
ax.set_title("라이다: 위에서 본 모습 (m)", color=INK)
ax.set_aspect("equal")
ax.set_xticks([-3, 0, 3])
ax.set_yticks([-2, 0, 2, 4])
ax.tick_params(colors=MUTED, length=0)
ax.spines[:].set_color("#d0d0d0")
fig.savefig(args.dir / "sensors.png")
print(f"저장 위치: {args.dir / 'sensors.png'}")
