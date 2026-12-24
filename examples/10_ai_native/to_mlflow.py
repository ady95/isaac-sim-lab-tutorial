"""10-4 run_sweep.py가 남긴 기록을 MLflow로 옮기기. 학습이 끝난 뒤 실행하며 GPU가 필요 없습니다.

    uv run --with mlflow python <이 폴더>/to_mlflow.py ../sweeps/swingup_force --db ../mlflow.db
    uv run --no-project --with mlflow mlflow ui --backend-store-uri sqlite:///../mlflow.db
"""

import argparse
import glob
import json
import os

import mlflow
from mlflow.entities import Metric
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

parser = argparse.ArgumentParser()
parser.add_argument("sweep_dir")
parser.add_argument("--db", default="mlflow.db")
parser.add_argument("--curves", nargs="*", default=["Train/mean_reward", "Metrics/success_rate"])
args = parser.parse_args()

mlflow.set_tracking_uri(f"sqlite:///{args.db}")
client = mlflow.MlflowClient()
name = os.path.basename(os.path.normpath(args.sweep_dir))
experiment = client.get_experiment_by_name(name)
if experiment is None:
    # 산출물이 실행한 폴더에 흩어지지 않게 데이터베이스 옆에 모은다
    store = os.path.join(os.path.dirname(os.path.abspath(args.db)), "mlartifacts", name)
    experiment = client.get_experiment(client.create_experiment(name, artifact_location=f"file://{store}"))
mlflow.set_experiment(name)
known = {r.info.run_name for r in client.search_runs([experiment.experiment_id], max_results=1000)}

for path in sorted(glob.glob(os.path.join(args.sweep_dir, "*", "manifest.json"))):
    with open(path, encoding="utf8") as f:
        m = json.load(f)
    if m["name"] in known:
        continue  # 두 번 실행해도 같은 기록이 중복되지 않게 한다
    with mlflow.start_run(run_name=m["name"]) as run:
        mlflow.log_params({"task": m["task"], "seed": m["seed"], **m["overrides"]})
        mlflow.set_tags({"status": m["status"], "git_commit": m["git_commit"], "gpu": m["gpu"]})
        mlflow.log_artifact(path)
        if m["status"] != "completed":
            continue
        mlflow.log_metrics({f"eval/{k}": v for k, v in m["metrics"].items()})
        events = glob.glob(os.path.join(os.path.dirname(m["checkpoint"]), "events.out.tfevents.*"))
        log = EventAccumulator(events[0], size_guidance={"scalars": 0})
        log.Reload()
        for tag in args.curves:
            points = [Metric(tag, e.value, int(e.wall_time * 1000), e.step) for e in log.Scalars(tag)]
            client.log_batch(run.info.run_id, metrics=points)
    print(f"[MLflow] {m['name']} ({m['status']})")
