"""부록 C 측정 조건 기록하기. 호스트명과 계정명은 넣지 않습니다.

Isaac Lab 저장소 폴더에서 실행합니다.

    uv run python <이 파일 경로> --out conditions.json
"""

import argparse
import importlib.metadata as metadata
import json
import os
import platform
import subprocess
from datetime import date

PACKAGES = ["torch", "warp-lang", "newton", "mujoco", "mujoco-warp", "rsl-rl-lib", "isaacsim"]
parser = argparse.ArgumentParser()
parser.add_argument("--out", default="conditions.json")
args = parser.parse_args()


def run(*command):
    """명령의 출력을 돌려줍니다. 명령이 없거나 실패하면 None입니다."""
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def cpu_name():
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo", encoding="utf8") as f:
            return next((line.split(":")[1].strip() for line in f if line.startswith("model name")), None)
    return platform.processor()


def os_name():
    try:
        return platform.freedesktop_os_release()["PRETTY_NAME"]
    except (OSError, AttributeError):
        return f"{platform.system()} {platform.release()}"


query = "--query-gpu=name,memory.total,memory.used,utilization.gpu,power.limit,driver_version"
gpus = run("nvidia-smi", query, "--format=csv,noheader")
changes = run("git", "status", "--porcelain", "--untracked-files=no")
record = {
    "date": date.today().isoformat(),
    "os": os_name(),
    "cpu": cpu_name(),
    "cpu_threads": os.cpu_count(),
    "gpu (name, total, used, util, power limit, driver)": gpus.splitlines() if gpus else None,
    "python": platform.python_version(),
    "isaaclab_tag": run("git", "describe", "--tags", "--always"),
    "isaaclab_commit": run("git", "rev-parse", "HEAD"),
    "isaaclab_modified": None if changes is None else bool(changes),
    "packages": {name: version(name) for name in PACKAGES},
}
with open(args.out, "w", encoding="utf8") as f:
    json.dump(record, f, ensure_ascii=False, indent=2)
print(json.dumps(record, ensure_ascii=False, indent=2))
