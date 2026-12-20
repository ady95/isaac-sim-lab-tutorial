"""07-2 시연 파일에서 앞쪽 N개 시연만 골라 새 파일로 저장하기.

시연 수에 따라 모방학습 결과가 어떻게 달라지는지 비교할 때 씁니다.
파일 속성(env_args 등)과 시연별 속성을 그대로 복사하고, 전체 스텝 수(total)만 다시 계산합니다.

    uv run python <이 파일 경로> datasets/generated_dataset.hdf5 datasets/gen_100.hdf5 --num_demos 100
"""

import argparse

import h5py

parser = argparse.ArgumentParser(description="시연 일부만 새 파일로 저장")
parser.add_argument("input_file", help="원본 HDF5 시연 파일")
parser.add_argument("output_file", help="저장할 HDF5 파일")
parser.add_argument("--num_demos", type=int, required=True, help="앞에서부터 고를 시연 수")
args = parser.parse_args()

with h5py.File(args.input_file, "r") as src, h5py.File(args.output_file, "w") as dst:
    names = sorted(src["data"].keys(), key=lambda k: int(k.split("_")[-1]))[: args.num_demos]
    if len(names) < args.num_demos:
        raise ValueError(f"원본에 시연이 {len(names)}개뿐입니다.")
    data = dst.create_group("data")
    for key, value in src["data"].attrs.items():
        data.attrs[key] = value
    total = 0
    for i, name in enumerate(names):
        src.copy(src["data"][name], data, name=f"demo_{i}")  # 번호를 0부터 다시 매김
        total += src["data"][name]["actions"].shape[0]
    data.attrs["total"] = total
    print(f"[부분집합] {args.input_file} → {args.output_file}: 시연 {len(names)}개, 전체 {total}스텝")
