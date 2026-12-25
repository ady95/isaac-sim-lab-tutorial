"""04-4: pick_place.py가 남긴 CSV를 조건별로 모아 성공률을 정리합니다. 시뮬레이터 없이 실행됩니다.

실행 예:
    python summarize.py
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

groups = defaultdict(list)
for file in sorted(Path("outputs/pick_place").glob("noise*.csv")):
    condition, seed = file.stem.rsplit("_seed", 1)
    with open(file, encoding="utf8") as f:
        groups[condition] += [{**row, "seed": seed} for row in csv.DictReader(f)]


def order(item):
    return [float("".join(c for c in part if c.isdigit() or c == ".")) for part in item[0].split("_")]


for condition, rows in sorted(groups.items(), key=order):
    good = [r for r in rows if r["success"] == "True"]
    n, p, z = len(rows), len(good) / len(rows), 1.96
    middle = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    episodes = defaultdict(list)
    for r in rows:
        episodes[r["seed"], r["episode"]].append(r["success"] == "True")
    seconds = sum(float(r["seconds"]) for r in good) / max(1, len(good))
    print(f"{condition:42s} 시드 {len({r['seed'] for r in rows})}개, 성공 {len(good):3d}/{n} = {p:.3f} "
          f"({middle - margin:.3f}~{middle + margin:.3f}), 세 개 모두 {sum(map(all, episodes.values())) / len(episodes):.2f}, {seconds:.2f}초")
