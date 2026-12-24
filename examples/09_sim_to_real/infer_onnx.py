"""09-3 내보낸 정책을 Isaac Lab과 PyTorch 없이 ONNX Runtime으로 실행하기.

    uv run --with onnxruntime python <이 파일 경로> --onnx <exported>/policy.onnx --obs obs.npy
    # PyTorch가 있는 환경에서는 TorchScript 정책과 출력을 비교
    uv run --with onnxruntime python <이 파일 경로> --onnx <exported>/policy.onnx --obs obs.npy --jit <exported>/policy.pt
"""

import argparse
import time

import numpy as np
import onnxruntime as ort

parser = argparse.ArgumentParser(description="ONNX 정책의 출력 일치와 추론 시간 확인")
parser.add_argument("--onnx", required=True)
parser.add_argument("--obs", default=None, help="eval_robustness.py --dump_obs로 저장한 정책 입력")
parser.add_argument("--random", type=int, default=0, help="--obs 대신 쓸 무작위 입력 개수 (10-5의 자동 점검용)")
parser.add_argument("--jit", default=None, help="비교할 TorchScript 정책 (선택)")
parser.add_argument("--repeat", type=int, default=20000, help="시간 측정 횟수")
args = parser.parse_args()

options = ort.SessionOptions()
options.intra_op_num_threads = 1  # 로봇의 작은 CPU를 가정해 스레드 하나만 사용
session = ort.InferenceSession(args.onnx, options, providers=["CPUExecutionProvider"])
name = session.get_inputs()[0].name
print(f"[ONNX] 입력 {session.get_inputs()[0].shape}, 출력 {session.get_outputs()[0].shape}")

if args.obs:
    obs = np.load(args.obs).astype(np.float32)
elif args.random:
    size = session.get_inputs()[0].shape[-1]
    obs = np.random.default_rng(0).normal(size=(args.random, size)).astype(np.float32)
else:
    parser.error("--obs 또는 --random이 필요합니다")
obs = obs.reshape(-1, obs.shape[-1])  # (스텝, 환경, 관측) → (개수, 관측)
actions = np.concatenate([session.run(None, {name: row[None]})[0] for row in obs])

if args.jit:
    import torch

    with torch.inference_mode():
        reference = torch.jit.load(args.jit, map_location="cpu")(torch.from_numpy(obs)).numpy()
    print(f"[비교] 입력 {len(obs)}개, 출력 차이 최대 {np.abs(actions - reference).max():.2e}")

times = np.empty(args.repeat)
for i in range(args.repeat):
    row = obs[i % len(obs)][None]
    start = time.perf_counter()
    session.run(None, {name: row})
    times[i] = time.perf_counter() - start
times = times[100:] * 1e6  # 처음 100회는 준비 시간이라 제외
print(f"[시간] CPU 스레드 1개, {len(times)}회: 중앙값 {np.median(times):.1f}us, 99% {np.percentile(times, 99):.1f}us")
