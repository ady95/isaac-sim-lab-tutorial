"""07-4 합성데이터 한 프레임을 RGB+박스, 깊이, 시맨틱 분할 세 칸으로 나란히 저장하기.

    uv run python <이 파일 경로> datasets/sdg_train_rand --frame 0 --out sdg_frame0.png

sdg_cubes.py가 BasicWriter로 저장한 파일(rgb_NNNN.png, distance_to_image_plane_NNNN.npy,
semantic_segmentation_NNNN.png, bounding_box_2d_tight_NNNN.npy 와 라벨 json)을 읽습니다.
"""

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw

parser = argparse.ArgumentParser(description="합성데이터 한 프레임 시각화")
parser.add_argument("folder", help="sdg_cubes.py 출력 폴더")
parser.add_argument("--frame", type=int, default=0, help="프레임 번호")
parser.add_argument("--out", required=True, help="저장할 PNG 경로")
args = parser.parse_args()

COLORS = {"red_cube": (255, 60, 60), "green_cube": (60, 220, 60), "blue_cube": (80, 120, 255)}


def path(name, ext):
    return os.path.join(args.folder, f"{name}_{args.frame:04d}.{ext}")


rgb = Image.open(path("rgb", "png")).convert("RGB")
draw = ImageDraw.Draw(rgb)
boxes = np.load(path("bounding_box_2d_tight", "npy"))
with open(path("bounding_box_2d_tight_labels", "json")) as f:
    labels = {int(k): v["class"] for k, v in json.load(f).items()}
for box in boxes:
    name = labels[int(box["semanticId"])]
    color = COLORS.get(name, (255, 255, 255))
    draw.rectangle([box["x_min"], box["y_min"], box["x_max"], box["y_max"]], outline=color, width=3)
    draw.text((box["x_min"] + 3, box["y_min"] + 3), name, fill=color)

# 깊이(m)는 가까울수록 밝게. 배경처럼 값이 무한대인 곳은 검게
depth = np.load(path("distance_to_image_plane", "npy")).astype(np.float32)
finite = np.isfinite(depth)
near, far = np.percentile(depth[finite], [1, 99]) if finite.any() else (0.0, 1.0)
gray = np.where(finite, 1.0 - np.clip((depth - near) / max(far - near, 1e-6), 0, 1), 0.0)
depth_img = Image.fromarray((gray * 255).astype(np.uint8)).convert("RGB")

seg = Image.open(path("semantic_segmentation", "png")).convert("RGB")

w, h = rgb.size
canvas = Image.new("RGB", (w * 3, h), (0, 0, 0))
for i, img in enumerate([rgb, depth_img, seg]):
    canvas.paste(img.resize((w, h)), (i * w, 0))
canvas.save(args.out)
print(f"[시각화] 프레임 {args.frame}: 박스 {len(boxes)}개 {sorted(labels.values())} -> {args.out}")
