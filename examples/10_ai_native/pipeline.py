"""10-5 학습 → 평가 → 녹화·내보내기 → ONNX 대조를 한 번에 실행하고 report.md를 남기기.

Isaac Lab 저장소 폴더에서 실행합니다. 앞 단계가 기준을 넘지 못하면 뒤 단계를 실행하지 않습니다.

    export PYTHONPATH=<이 폴더>
    uv run --extra video --with onnxruntime python <이 폴더>/pipeline.py --out ../pipeline_run
"""

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.dirname(HERE)
parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Tutorial-Cartpole-Swingup-V3")
parser.add_argument("--register", default="swingup")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_iterations", type=int, default=300)
parser.add_argument("--min_success", type=float, default=0.95, help="이 성공률을 넘어야 내보내기로 넘어감")
parser.add_argument("--max_onnx_diff", type=float, default=1e-4)
parser.add_argument("--out", default="pipeline_run")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
report = [f"# {args.task} (시드 {args.seed})", "", "| 단계 | 결과 | 시간(초) |", "|---|---|---:|"]


def finish(code):
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf8") as f:
        f.write("\n".join(report) + "\n")
    print("\n".join(report))
    sys.exit(code)


def stage(name, command, check):
    """명령을 실행하고 check(출력)이 돌려준 (통과 여부, 설명)을 보고서에 적습니다."""
    print(f"[단계] {name}", flush=True)
    start = time.time()
    run = subprocess.run(command, capture_output=True, text=True, errors="replace")
    with open(os.path.join(args.out, f"{name}.log"), "w", encoding="utf8") as f:
        f.write(run.stdout + run.stderr)
    passed, note = check(run.stdout) if run.returncode == 0 else (False, f"종료 코드 {run.returncode}")
    report.append(f"| {name} | {'통과' if passed else '실패'}: {note} | {time.time() - start:.0f} |")
    if not passed:
        finish(1)


isaaclab = shutil.which("isaaclab") or os.path.join(os.path.dirname(sys.executable), "isaaclab")
common = ["--rl_library", "rsl_rl", "--task", args.task, "--external_callback", f"{args.register}.register"]
run_name = f"pipeline_{int(time.time())}"
last = f"model_{args.max_iterations - 1}.pt"


def find_checkpoint(_=None):
    found = glob.glob(f"logs/rsl_rl/*/*_{run_name}/{last}")
    return (True, last) if found else (False, "체크포인트 없음")


train = [isaaclab, "train", *common, "--seed", str(args.seed), "--run_name", run_name]
stage("train", [*train, "--max_iterations", str(args.max_iterations)], find_checkpoint)
checkpoint = glob.glob(f"logs/rsl_rl/*/*_{run_name}/{last}")[0]
run_dir = os.path.dirname(checkpoint)


def check_success(output):
    success = float(re.findall(r"model_\d+\.pt \| [\d.]+ \| ([\d.]+)", output)[-1])
    return success >= args.min_success, f"성공률 {success:.3f} (기준 {args.min_success})"


evaluate = [sys.executable, os.path.join(EXAMPLES, "06_reinforcement_learning", "eval_checkpoint.py")]
stage("evaluate", [*evaluate, "--task", args.task, "--register", args.register, "--checkpoint", checkpoint], check_success)


def check_export(_):
    clips = glob.glob(os.path.join(run_dir, "videos", "**", "*.mp4"), recursive=True)
    exported = glob.glob(os.path.join(run_dir, "exported", "policy.*"))
    for path in clips + exported:
        shutil.copy(path, args.out)
    return bool(clips) and len(exported) == 3, f"영상 {len(clips)}개, 정책 파일 {len(exported)}개"


play = [isaaclab, "play", *common, "--num_envs", "16", "--checkpoint", os.path.abspath(checkpoint)]
stage("record_export", [*play, "--video", "--video_length", "600", "--viz", "newton_gl"], check_export)


def check_onnx(output):
    diff = float(re.findall(r"출력 차이 최대 ([\d.e+-]+)", output)[-1])
    return diff <= args.max_onnx_diff, f"출력 차이 {diff:.1e} (기준 {args.max_onnx_diff:.0e})"


onnx = [sys.executable, os.path.join(EXAMPLES, "09_sim_to_real", "infer_onnx.py")]
onnx += ["--onnx", os.path.join(args.out, "policy.onnx"), "--jit", os.path.join(args.out, "policy.pt")]
stage("onnx", [*onnx, "--random", "1000", "--repeat", "2000"], check_onnx)
finish(0)
