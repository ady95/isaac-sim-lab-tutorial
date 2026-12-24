"""10-3 GPU별 환경 수에 따른 처리량과 메모리 그림 그리기 (GPU 불필요).

    uv run --with matplotlib python plot_bench.py --csv bench_3060.csv bench_3090.csv --out bench.png
"""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--csv", nargs="+", required=True, help="bench_gpu.py가 만든 CSV (GPU마다 하나)")
parser.add_argument("--task", default="Isaac-Velocity-Rough-UnitreeGo2")
parser.add_argument("--physics", default="newton_mjwarp")
parser.add_argument("--out", default="bench.png")
args = parser.parse_args()

installed = {font.name for font in font_manager.fontManager.ttflist}
for korean in ("Malgun Gothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"):
    if korean in installed:
        plt.rcParams["font.family"] = korean
        break
INK, MUTED = "#191919", "#666666"
STYLES = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^")]
PANELS = [("total_fps", 1000, "처리량 (천 스텝/초)"), ("gpu_mem_peak_gb", 1, "GPU 메모리 최대 (GB)")]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), dpi=160)
for path, (color, marker) in zip(args.csv, STYLES):
    with open(path, encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["task"] == args.task and r["physics"] == args.physics]
    rows = [r for r in rows if r["status"] == "completed"]
    name = rows[0]["gpu"].replace("NVIDIA GeForce ", "")
    for ax, (key, scale, _) in zip(axes, PANELS):
        points = {}
        for r in rows:
            points.setdefault(int(r["num_envs"]), []).append(float(r[key]) / scale)
        x = sorted(points)
        ax.plot(x, [sum(points[i]) / len(points[i]) for i in x], color=color, lw=2, marker=marker, ms=7, label=name)
for ax, (_, _, label) in zip(axes, PANELS):
    ax.set_xscale("log", base=2)
    ticks = sorted({int(t) for line in ax.get_lines() for t in line.get_xdata()})
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks], fontsize=8)
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.set_title(label, color=INK, fontsize=10, loc="left")
    ax.set_xlabel("환경 수", color=MUTED)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(args.out)
print(f"저장: {args.out}")
