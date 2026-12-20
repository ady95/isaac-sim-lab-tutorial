"""08-5 GR00T N1.6 기본 모델을 데모 데이터에 개루프로 돌려 부위별 오차와 추론 시간을 재기.

Isaac-GR00T 저장소(n1.6.1-release) 폴더에서, 그 저장소의 가상환경으로 실행합니다.

    uv run python <이 파일 경로> --traj_ids 0 1 2 3 4 --plot gr00t_parts.png

공식 standalone_inference_script.py의 궤적 실행 함수를 그대로 가져다 쓰고,
오차를 몸 부위(왼팔, 오른손 등)별로 나눠 출력합니다. torch.compile은 쓰지 않습니다(즉시 실행 모드).
"""

import argparse
import importlib.util
import logging

import numpy as np
import torch

parser = argparse.ArgumentParser(description="GR00T 개루프 부위별 오차")
parser.add_argument("--model_path", default="nvidia/GR00T-N1.6-3B")
parser.add_argument("--dataset_path", default="demo_data/gr1.PickNPlace")
parser.add_argument("--embodiment_tag", default="GR1")
parser.add_argument("--traj_ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
parser.add_argument("--steps", type=int, default=200, help="궤적마다 평가할 스텝 수")
parser.add_argument("--action_horizon", type=int, default=8, help="한 번 추론한 행동 묶음에서 실행할 스텝 수")
parser.add_argument("--plot", default=None, help="오른팔 관절 2개와 오른손 관절 2개를 그린 PNG 경로")
args = parser.parse_args()

spec = importlib.util.spec_from_file_location("sis", "scripts/deployment/standalone_inference_script.py")
sis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sis)
logging.getLogger().setLevel(logging.WARNING)

tag = sis.EmbodimentTag[args.embodiment_tag]  # 예: GR1
policy = sis.Gr00tPolicy(embodiment_tag=tag, model_path=args.model_path, device="cuda")
loader = sis.LeRobotEpisodeLoader(dataset_path=args.dataset_path, modality_configs=policy.get_modality_config())

parts_err = {}
times = []
first = {}  # 첫 궤적의 오른팔·오른손 값 (그림용)
for traj_id in args.traj_ids:
    state_keys, action_keys, pred, traj, steps, timing, _ = sis.run_single_trajectory(
        policy, loader, traj_id, tag, steps=args.steps, action_horizon=args.action_horizon
    )
    pred = np.array(pred)[:steps]
    start = 0
    for key in action_keys:
        gt = np.vstack(list(traj[f"action.{key}"]))[:steps]
        p = pred[:, start : start + gt.shape[1]]
        parts_err.setdefault(key, []).append(((gt - p) ** 2).mean())
        if traj_id == args.traj_ids[0] and key in ("right_arm", "right_hand"):
            name = key.split("_")[1]
            first[f"{name}_gt"], first[f"{name}_pred"] = gt, p
        start += gt.shape[1]
    times += timing["inference_times"]  # 첫 추론(준비 시간)은 공식 함수가 이미 제외

print(f"[GR00T] 모델 {args.model_path}, 궤적 {args.traj_ids}, 궤적마다 {args.steps}스텝, 행동 묶음 {args.action_horizon}스텝")
print("[GR00T] 부위 | 개루프 MSE (궤적 평균)")
for key, errs in parts_err.items():
    print(f"[GR00T] {key} | {np.mean(errs):.4f}")
if times:
    t = np.array(times)
    print(f"[GR00T] 추론 {len(t)}회: 평균 {t.mean() * 1000:.1f}ms, 최소 {t.min() * 1000:.1f}ms, 최대 {t.max() * 1000:.1f}ms")
print(f"[GR00T] GPU 메모리 최대 할당 {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB", flush=True)

if args.plot and first:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Noto Sans CJK JP", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    panels = [("arm", 0, "오른팔 관절 1"), ("arm", 3, "오른팔 관절 4"), ("hand", 0, "오른손 관절 1"), ("hand", 3, "오른손 관절 4")]
    for ax, (part, j, title) in zip(axes, panels):
        ax.plot(first[f"{part}_gt"][:, j], color="tab:blue", lw=2, label="시연(정답)")
        ax.plot(first[f"{part}_pred"][:, j], color="tab:orange", lw=1.2, label="GR00T 예측")
        ax.set_title(title)
        ax.set_xlabel("스텝 (20Hz)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(args.plot, dpi=110)
    print(f"[그림] {args.plot}", flush=True)
