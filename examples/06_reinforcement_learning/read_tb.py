"""06-6 TensorBoard 기록을 표로 읽기.

학습 결과 폴더에 있는 events.out.tfevents.* 파일에서 지정한 값을 몇 반복 간격으로 뽑아 출력합니다.
TensorBoard 화면을 띄울 수 없는 원격 서버에서 숫자로 확인할 때 씁니다.

    uv run python <이 파일 경로> <결과 폴더> --every 10
"""

import argparse
import glob
import os

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

DEFAULT_TAGS = [
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Metrics/success_rate",
    "Episode_Termination/time_out",
    "Policy/mean_std",
    "Loss/learning_rate",
]

parser = argparse.ArgumentParser(description="TensorBoard 기록을 표로 읽기")
parser.add_argument("run_dir", help="학습 결과 폴더 (logs/rsl_rl/<실험>/<시각_이름>)")
parser.add_argument("--every", type=int, default=10, help="몇 반복마다 한 줄씩 출력할지")
parser.add_argument("--tags", nargs="+", default=DEFAULT_TAGS, help="출력할 값 이름")
args = parser.parse_args()

event_file = sorted(glob.glob(os.path.join(args.run_dir, "events.out.tfevents.*")))[-1]
acc = EventAccumulator(event_file, size_guidance={"scalars": 0})  # 0 = 모든 값을 읽음
acc.Reload()
available = acc.Tags()["scalars"]
tags = [t for t in args.tags if t in available]
series = {t: {e.step: e.value for e in acc.Scalars(t)} for t in tags}
last_step = max(max(s) for s in series.values())

print("iter | " + " | ".join(tags))
for step in sorted(set(range(0, last_step + 1, args.every)) | {last_step}):
    row = [f"{series[t][step]:.4g}" if step in series[t] else "-" for t in tags]
    print(f"{step} | " + " | ".join(row))
