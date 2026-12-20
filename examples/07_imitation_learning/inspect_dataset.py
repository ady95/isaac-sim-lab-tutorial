"""07-1 시연 데이터(HDF5) 들여다보기.

Isaac Lab이 기록한 시연 파일의 구조와 시연별 길이, 성공 여부를 출력합니다.
Isaac Lab 환경 없이 h5py만 있으면 실행됩니다.

    uv run python <이 파일 경로> datasets/dataset.hdf5
"""

import argparse

import h5py
import numpy as np

parser = argparse.ArgumentParser(description="시연 데이터(HDF5) 들여다보기")
parser.add_argument("dataset", help="HDF5 파일 경로")
parser.add_argument("--tree", action="store_true", help="첫 시연의 전체 키 구조를 출력")
args = parser.parse_args()


def print_tree(group, indent=0):
    """그룹 안의 데이터셋 이름과 모양을 들여쓰기로 출력합니다."""
    for key, item in group.items():
        if isinstance(item, h5py.Dataset):
            print(f"{'  ' * indent}{key}: {item.shape} {item.dtype}")
        else:
            print(f"{'  ' * indent}{key}/")
            print_tree(item, indent + 1)


with h5py.File(args.dataset, "r") as f:
    data = f["data"]
    print(f"[데이터] 파일 속성: {dict(data.attrs)}" if len(data.attrs) < 3 else f"[데이터] 파일 속성 키: {list(data.attrs)}")
    names = sorted(data.keys(), key=lambda k: int(k.split("_")[-1]))
    print(f"[데이터] 시연 수: {len(names)}")

    first = data[names[0]]
    print(f"[데이터] 첫 시연 '{names[0]}'의 최상위 키: {list(first.keys())}")
    print(f"[데이터] 첫 시연의 속성: {dict(first.attrs)}")
    if args.tree:
        print_tree(first)

    lengths, successes = [], []
    for name in names:
        demo = data[name]
        lengths.append(demo["actions"].shape[0])
        successes.append(bool(demo.attrs.get("success", False)))
    lengths = np.array(lengths)
    print(f"[데이터] 행동 차원: {first['actions'].shape[1]}")
    print(f"[데이터] 시연 길이(스텝): 최소 {lengths.min()}, 평균 {lengths.mean():.1f}, 최대 {lengths.max()}")
    print(f"[데이터] 성공 표시된 시연: {sum(successes)}/{len(names)}")
    for name, n, ok in zip(names, lengths, successes):
        print(f"  {name}: {n}스텝, success={ok}")
