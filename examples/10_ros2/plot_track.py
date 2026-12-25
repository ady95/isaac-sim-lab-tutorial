"""04-5: sim_bridge.py가 남긴 이동 자취를 위에서 본 그림으로 그립니다. 시뮬레이터 없이 실행됩니다(matplotlib 필요).

실행 예:
    python plot_track.py outputs/sim_bridge/track_timeout0.5.csv outputs/sim_bridge/track_timeout0.csv
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

installed = {font.name for font in font_manager.fontManager.ttflist}
for korean in ("Malgun Gothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"):
    if korean in installed:
        plt.rcParams["font.family"] = korean
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e2", "font.size": 12})

figure, axes = plt.subplots(figsize=(8, 5))
for name, color, style in zip(sys.argv[1:], ("#2a78d6", "#eb6834"), ("-", "--")):
    with open(name) as f:
        rows = np.array([[float(v) for v in row] for row in list(csv.reader(f))[1:]])
    timeout = Path(name).stem.removeprefix("track_timeout")
    label = "명령이 끊기면 멈춤" if float(timeout) else "마지막 명령을 계속 따름"
    axes.plot(rows[:, 1], rows[:, 2], color=color, ls=style, lw=2, label=label)
    axes.plot(rows[-1, 1], rows[-1, 2], "o", color=color, ms=8)
axes.plot(0, 0, "s", color="#4a4a47", ms=9)
axes.annotate("출발", (0, 0), (0.05, -0.12))
axes.add_patch(plt.Circle((1.8, 0.9), 0.1, color="#d03b3b"))
axes.annotate("빨간 공", (1.8, 0.9), (1.93, 0.87))
axes.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
axes.legend(frameon=False, loc="upper left")
figure.tight_layout()
out = Path(sys.argv[1]).with_name("track.png")
figure.savefig(out, dpi=130)
print(f"저장 위치: {out}")
