"""09-2 무작위화 범위별 정책의 성공률을 그림으로 비교하기 (GPU 불필요).

    uv run --with matplotlib python plot_robustness.py --csv robustness_results.csv --out robustness.png
"""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default="robustness_results.csv")
parser.add_argument("--out", default="robustness.png")
parser.add_argument("--seeds", nargs="+", default=["42", "1"])
args = parser.parse_args()

installed = {font.name for font in font_manager.fontManager.ttflist}
for korean in ("Malgun Gothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"):
    if korean in installed:
        plt.rcParams["font.family"] = korean
        break
plt.rcParams["axes.unicode_minus"] = False
INK, MUTED = "#191919", "#666666"
POLICIES = [
    ("dr_none", "무작위화 없음", "#257de0", "o"),
    ("dr_default", "기본 무작위화", "#f47230", "s"),
    ("dr_wide", "넓은 무작위화", "#00b894", "^"),
]
BASE = {"friction": 1.0, "mass_scale": 1.0, "noise_scale": 0.0, "delay_steps": 0.0, "push": 0.0}
PANELS = [("friction", "마찰 계수"), ("delay_steps", "행동 지연 (스텝, 1스텝=20ms)"), ("push", "5초마다 밀기 (m/s)")]
with open(args.csv, encoding="utf8") as f:
    rows = [r for r in csv.DictReader(f) if r["seed"] in args.seeds]

fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), sharey=True, dpi=160)
for ax, (key, label) in zip(axes, PANELS):
    for policy, name, color, marker in POLICIES:
        points = {}
        for r in rows:
            others_at_base = all(float(r[k]) == v for k, v in BASE.items() if k != key)
            if r["policy"] == policy and others_at_base:
                points.setdefault(float(r[key]), []).append(float(r["success"]))
        x = sorted(points)
        ax.plot(x, [sum(points[i]) / len(points[i]) for i in x], color=color, lw=2, marker=marker, ms=7, label=name)
        for i in x:  # 시드별 값
            ax.scatter([i] * len(points[i]), points[i], s=14, color=color, alpha=0.45, linewidths=0)
    ax.set_xticks(x)
    ax.set_xlabel(label, color=MUTED)
    ax.set_ylim(0, 1.03)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
axes[0].set_ylabel("성공률", color=MUTED)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(args.out)
print(f"저장: {args.out}")
