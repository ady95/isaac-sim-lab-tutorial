"""04-1, 04-2의 그래프를 그립니다. 시뮬레이터 없이 실행됩니다(matplotlib 필요).

실행 예:
    python joint_control.py
    python plot_control.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from franka_kinematics import READY, inverse, jacobian, look_down

installed = {font.name for font in font_manager.fontManager.ttflist}
for korean in ("Malgun Gothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"):
    if korean in installed:
        plt.rcParams["font.family"] = korean
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e2", "font.size": 12})
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
OUT = Path("outputs/joint_control")


def curves(file: Path) -> dict:
    data = defaultdict(list)
    with open(file, encoding="utf8") as f:
        for name, *values in list(csv.reader(f))[1:]:
            data[name].append([float(v) for v in values])
    return {name: np.array(v) for name, v in data.items()}


figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
for (name, d), color in zip(curves(OUT / "position.csv").items(), (ORANGE, BLUE)):
    left.plot(d[:, 0], d[:, 2], color=color, lw=2, label=f"목표를 {name}")
left.set(title="관절 1의 속도", xlabel="시간 (초)", ylabel="속도 (도/s)", xlim=(0, 3))
left.legend(frameon=False)
gains = curves(OUT / "gains.csv")
for key, label, color in (("1.0/1.0", "처음 게인", BLUE), ("1.0/0.1", "감쇠만 1/10", GREEN),
                          ("0.02/0.1", "강성 1/50, 감쇠 1/500", ORANGE)):
    right.plot(gains[key][:, 0], gains[key][:, 1], color=color, lw=2, label=label)
right.axhline(30, color="#8a8984", lw=1, ls="--")
right.set(title="게인에 따른 관절 1의 각도 (목표 30도)", xlabel="시간 (초)", ylabel="각도 (도)", xlim=(0, 1.5))
right.legend(frameon=False, loc="lower right")
figure.tight_layout()
figure.savefig(OUT / "control.png", dpi=130)

q, xs, plain, damped = READY, np.linspace(0.5, 0.805, 62), [], []
for x in xs:
    q, _, _ = inverse(look_down([x, 0.0, 0.1]), q, 0.01, 2000)
    j, move = jacobian(q), np.array([0.001, 0, 0, 0, 0, 0])
    plain.append(np.degrees(abs(np.linalg.pinv(j) @ move).max()))
    damped.append(np.degrees(abs(j.T @ np.linalg.solve(j @ j.T + 0.05**2 * np.eye(6), move)).max()))
figure, axes = plt.subplots(figsize=(8, 4))
axes.plot(xs, plain, color=ORANGE, lw=2, label="감쇠 없음")
axes.plot(xs, damped, color=BLUE, lw=2, label="감쇠 0.05")
axes.set(xlabel="로봇 받침에서 손끝까지의 거리 x (m)", ylabel="1 mm 전진에 필요한 관절 이동량 (도)", ylim=(0, None))
axes.legend(frameon=False)
figure.tight_layout()
figure.savefig(OUT / "singularity.png", dpi=130)
print(f"저장 위치: {OUT / 'control.png'}, {OUT / 'singularity.png'}")
