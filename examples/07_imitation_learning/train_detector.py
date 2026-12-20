"""07-4 합성데이터로 큐브 탐지 모델을 학습하고 평가하기.

sdg_cubes.py가 만든 폴더(BasicWriter 형식)를 읽어 torchvision의 Faster R-CNN(MobileNetV3 백본)을
학습시키고, 다른 시드로 만든 평가용 폴더에서 클래스별 AP(IoU 0.5)를 계산합니다.

    uv run python <이 파일 경로> --train datasets/sdg_train --test datasets/sdg_test --epochs 10

처음 실행할 때 COCO로 사전학습된 가중치를 내려받습니다.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
from torchvision.transforms.functional import to_tensor

CLASSES = ["red_cube", "green_cube", "blue_cube"]  # 탐지 클래스 번호는 1부터 (0은 배경)

parser = argparse.ArgumentParser(description="합성데이터로 큐브 탐지 모델 학습과 평가")
parser.add_argument("--train", required=True, help="학습용 합성데이터 폴더")
parser.add_argument("--test", nargs="+", required=True, help="평가용 폴더 (여러 개 가능)")
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()


class SdgDataset(torch.utils.data.Dataset):
    """BasicWriter 출력에서 RGB 이미지와 2D 박스(bounding_box_2d_tight)를 읽습니다."""

    def __init__(self, folder):
        self.folder = folder
        self.ids = sorted(os.path.basename(p)[4:8] for p in glob.glob(os.path.join(folder, "rgb_*.png")))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        fid = self.ids[i]
        image = to_tensor(Image.open(os.path.join(self.folder, f"rgb_{fid}.png")).convert("RGB"))
        boxes_raw = np.load(os.path.join(self.folder, f"bounding_box_2d_tight_{fid}.npy"))
        with open(os.path.join(self.folder, f"bounding_box_2d_tight_labels_{fid}.json")) as f:
            id_to_class = {int(k): v["class"] for k, v in json.load(f).items()}
        boxes, labels = [], []
        for b in boxes_raw:
            name = id_to_class.get(int(b["semanticId"]))
            if name not in CLASSES:
                continue
            boxes.append([b["x_min"], b["y_min"], b["x_max"], b["y_max"]])
            labels.append(CLASSES.index(name) + 1)
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        return image, target


def collate(batch):
    return tuple(zip(*batch))


def average_precision(preds, gts, cls, iou_thr=0.5):
    """한 클래스의 AP를 계산합니다 (모든 점 보간, PASCAL VOC 방식)."""
    scores, matched, n_gt = [], [], 0
    for p, g in zip(preds, gts):
        gt_boxes = g["boxes"][g["labels"] == cls]
        n_gt += len(gt_boxes)
        keep = p["labels"] == cls
        pb, ps = p["boxes"][keep], p["scores"][keep]
        used = torch.zeros(len(gt_boxes), dtype=torch.bool)
        for j in torch.argsort(ps, descending=True):
            scores.append(ps[j].item())
            if len(gt_boxes) == 0:
                matched.append(False)
                continue
            ious = box_iou(pb[j : j + 1], gt_boxes)[0]
            k = int(torch.argmax(ious))
            ok = ious[k] >= iou_thr and not used[k]
            if ok:
                used[k] = True
            matched.append(bool(ok))
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-np.array(scores))
    tp = np.cumsum(np.array(matched)[order])
    fp = np.cumsum(~np.array(matched)[order])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1)
    mrec = np.concatenate([[0], recall, [1]])
    mpre = np.concatenate([[0], precision, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(model, folder, device):
    data = SdgDataset(folder)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, collate_fn=collate, num_workers=2)
    preds, gts = [], []
    model.eval()
    with torch.no_grad():
        for images, targets in loader:
            out = model([im.to(device) for im in images])
            preds += [{k: v.cpu() for k, v in o.items()} for o in out]
            gts += list(targets)
    aps = [average_precision(preds, gts, c + 1) for c in range(len(CLASSES))]
    return aps, len(data)


def main():
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = SdgDataset(args.train)
    loader = torch.utils.data.DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=2
    )
    model = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT")  # COCO 사전학습
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(CLASSES) + 1)  # 출력층만 새로
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

    print(f"[탐지] 학습 {args.train}: 이미지 {len(train_data)}장, 에포크 {args.epochs}")
    start = time.time()
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for images, targets in loader:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(images, targets).values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"[탐지] 에포크 {epoch + 1}: 평균 손실 {total / len(loader):.4f}")
    print(f"[탐지] 학습 시간 {time.time() - start:.1f}초")

    for folder in args.test:
        aps, n = evaluate(model, folder, device)
        detail = ", ".join(f"{c} {a:.3f}" for c, a in zip(CLASSES, aps))
        print(f"[탐지] 평가 {folder} ({n}장): mAP@0.5 {np.nanmean(aps):.3f} ({detail})")


if __name__ == "__main__":
    main()
