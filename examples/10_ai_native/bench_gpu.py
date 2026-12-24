"""10-3 같은 학습 조건 묶음을 공식 벤치마크로 측정해 CSV 한 장으로 모으기.

Isaac Lab 저장소 폴더에서 실행합니다. GPU마다 한 번씩 실행한 뒤 CSV를 비교합니다.

    uv run --extra isaacsim python <이 파일 경로> --out bench_3090.csv
    uv run python <이 파일 경로> --out bench_3090.csv --only newton   # Isaac Sim 없이

측정 중에는 다른 GPU 작업과 녹화를 하지 않습니다. 이미 CSV에 있는 조건은 건너뛰므로 중간에 멈춰도 이어집니다.
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import tempfile

GO2F, GO2R = "Isaac-Velocity-Flat-UnitreeGo2", "Isaac-Velocity-Rough-UnitreeGo2"
NEWTON, PHYSX = "newton_mjwarp", "isaacsim_physx"
# (과제, 물리, 환경 수, 반복 측정 횟수)
CASES = [
    ("Isaac-Cartpole", NEWTON, 4096, 3),
    (GO2F, NEWTON, 4096, 3),
    (GO2R, NEWTON, 4096, 3),
    (GO2F, PHYSX, 4096, 3),
    *[(GO2R, NEWTON, n, 1) for n in (1024, 2048, 8192, 16384, 32768)],
]
FIELDS = (
    "gpu,cpu,task,physics,num_envs,run,status,total_fps,collection_fps,iter_time_s,"
    "gpu_mem_peak_gb,ram_peak_gb,scene_s,first_step_s,isaaclab,git_commit"
).split(",")

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--iterations", type=int, default=30)
parser.add_argument("--timeout", type=int, default=900, help="측정 하나의 제한 시간 (초)")
parser.add_argument("--only", choices=["newton", "physx"], default=None)
args = parser.parse_args()


def measure(task, physics, num_envs):
    """벤치마크를 별도 프로세스로 한 번 실행하고 필요한 값만 꺼냅니다. 실패하면 오류 종류를 돌려줍니다."""
    with tempfile.TemporaryDirectory() as folder:
        command = [os.path.join(os.path.dirname(sys.executable), "isaaclab"), "benchmark", "training"]
        command += ["--rl_library", "rsl_rl", "--task", task, "--num_envs", str(num_envs), "--seed", "42"]
        command += ["--max_iterations", str(args.iterations), "--benchmark_formatter", "schema"]
        command += ["--output_path", folder, f"physics={physics}"]
        try:
            run = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=args.timeout)
        except subprocess.TimeoutExpired:
            return {"status": "timeout"}
        files = glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)
        if not files:
            log = run.stdout + run.stderr
            return {"status": "out_of_memory" if "out of memory" in log.lower() else f"error_{run.returncode}"}
        with open(files[0], encoding="utf8") as f:
            d = json.load(f)
    r, hw = d["runtime"], d["hardware"]
    # hostname은 일부러 옮기지 않는다 (공개 저장소에 올릴 수 있는 값만 남김)
    return {
        "gpu": hw["gpu_devices"][0]["name"],
        "cpu": hw["cpu_name"],
        "status": d["run"]["status"],
        "total_fps": round(r["total_fps"]["mean"]),
        "collection_fps": round(r["collection_fps"]["mean"]),
        "iter_time_s": round(r["steps_per_iteration"] / r["total_fps"]["mean"], 3),
        "gpu_mem_peak_gb": d["resources"]["gpu_mem_gb"]["peak"],
        "ram_peak_gb": d["resources"]["ram_gb"]["peak"],
        "scene_s": round(r["startup_time_s"]["env_creation"], 1),
        "first_step_s": round(r["startup_time_s"]["first_step"], 1),
        "isaaclab": d["versions"]["isaaclab_release"],
        "git_commit": d["versions"]["git_commit"][:7],
    }


done = set()
if os.path.exists(args.out):
    with open(args.out, encoding="utf8") as f:
        done = {(r["task"], r["physics"], r["num_envs"], r["run"]) for r in csv.DictReader(f)}
else:
    with open(args.out, "w", encoding="utf8", newline="") as f:
        csv.DictWriter(f, FIELDS).writeheader()

for task, physics, num_envs, repeat in CASES:
    if args.only and args.only not in physics:
        continue
    for run in range(1, repeat + 1):
        if (task, physics, str(num_envs), str(run)) in done:
            continue
        row = {"task": task, "physics": physics, "num_envs": num_envs, "run": run, **measure(task, physics, num_envs)}
        with open(args.out, "a", encoding="utf8", newline="") as f:
            csv.DictWriter(f, FIELDS).writerow(row)
        print(" | ".join(str(row.get(k, "")) for k in FIELDS[2:12]), flush=True)
