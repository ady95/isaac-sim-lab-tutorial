"""10-4 조합표(JSON)대로 학습과 평가를 실행하고, 실행마다 재현에 필요한 기록을 남기기.

Isaac Lab 저장소 폴더에서 실행합니다.

    export PYTHONPATH=<이 폴더>
    uv run python <이 폴더>/run_sweep.py <이 폴더>/sweep_example.json --out ../sweeps --parallel 3

실행마다 <out>/<이름>/<실행 이름>/ 폴더에 manifest.json, train.log, eval.log를 만듭니다.
manifest의 상태가 completed인 실행은 건너뛰므로, 멈춘 뒤 같은 명령을 다시 실행하면 이어집니다.
"""

import argparse
import datetime
import glob
import importlib.metadata
import itertools
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.dirname(sys.executable)

parser = argparse.ArgumentParser()
parser.add_argument("sweep", help="조합표 JSON")
parser.add_argument("--out", default="sweeps")
parser.add_argument("--parallel", type=int, default=1, help="동시에 실행할 학습 수 (성능을 잴 때는 1)")
args = parser.parse_args()
with open(args.sweep, encoding="utf8") as f:
    SWEEP = json.load(f)
ROOT = os.path.join(args.out, SWEEP["name"])


def shell(*command):
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


def provenance():
    """결과를 나중에 다시 만들 수 있게 코드와 장비를 기록합니다. 호스트 이름과 계정은 남기지 않습니다."""
    return {
        "git_commit": shell("git", "rev-parse", "HEAD"),
        "git_dirty": bool(shell("git", "status", "--porcelain", "--untracked-files=no")),
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "newton", "warp-lang", "rsl-rl-lib")},
        "gpu": shell("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
    }


def run_one(overrides, seed):
    short = "_".join(f"{k.split('.')[-1]}{v}" for k, v in overrides.items())
    name = f"{short or 'base'}_s{seed}"
    folder = os.path.join(ROOT, name)
    manifest_path = os.path.join(folder, "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf8") as f:
            if json.load(f)["status"] == "completed":
                return f"{name}: 건너뜀 (완료됨)"
    os.makedirs(folder, exist_ok=True)
    hydra = [f"{k}={v}" for k, v in overrides.items()]
    run_name = f"{SWEEP['name']}_{name}"
    train = [os.path.join(BIN, "isaaclab"), "train", "--rl_library", "rsl_rl", "--task", SWEEP["task"]]
    train += ["--external_callback", f"{SWEEP['register']}.register", "--seed", str(seed), "--run_name", run_name]
    train += ["--max_iterations", str(SWEEP["max_iterations"]), *hydra]
    record = {
        "name": name,
        "task": SWEEP["task"],
        "seed": seed,
        "overrides": overrides,
        "train_command": " ".join(["isaaclab", *train[1:]]),
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "status": "running",
        **provenance(),
    }

    def save():
        with open(manifest_path, "w", encoding="utf8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

    save()
    start = time.time()
    with open(os.path.join(folder, "train.log"), "w") as log:
        code = subprocess.run(train, stdout=log, stderr=subprocess.STDOUT).returncode
    record["train_seconds"] = round(time.time() - start)
    checkpoints = glob.glob(f"logs/rsl_rl/*/*_{run_name}/model_{SWEEP['max_iterations'] - 1}.pt")
    if code != 0 or not checkpoints:
        record.update(status="failed", exit_code=code)
        save()
        return f"{name}: 학습 실패 (종료 코드 {code}), {folder}/train.log 확인"
    record["checkpoint"] = max(checkpoints, key=os.path.getmtime)
    # --checkpoint는 값을 여러 개 받으므로, 덮어쓰기 옵션을 그 앞에 둔다
    evaluate = [sys.executable, os.path.join(HERE, "..", "06_reinforcement_learning", "eval_checkpoint.py")]
    evaluate += ["--task", SWEEP["task"], "--register", SWEEP["register"], *hydra]
    evaluate += ["--checkpoint", record["checkpoint"]]
    result = subprocess.run(evaluate, capture_output=True, text=True, errors="replace")
    with open(os.path.join(folder, "eval.log"), "w") as log:
        log.write(result.stdout + result.stderr)
    numbers = re.findall(r"model_\d+\.pt \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)", result.stdout)
    if not numbers:
        record["status"] = "eval_failed"
        save()
        return f"{name}: 평가 실패, {folder}/eval.log 확인"
    survived, success, angle = map(float, numbers[0])
    record.update(status="completed", metrics={"survived": survived, "success": success, "mean_angle": angle})
    save()
    return f"{name}: 성공률 {success:.3f}, 학습 {record['train_seconds']}초"


keys = list(SWEEP["grid"])
jobs = [
    (dict(zip(keys, values)), seed)
    for values in itertools.product(*SWEEP["grid"].values())
    for seed in SWEEP["seeds"]
]
print(f"[실험] {SWEEP['name']}: {len(jobs)}개, 동시에 {args.parallel}개", flush=True)
with ThreadPoolExecutor(args.parallel) as pool:
    for message in pool.map(lambda job: run_one(*job), jobs):
        print(f"[실험] {message}", flush=True)
