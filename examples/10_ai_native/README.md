# 10. AI Native 로봇 개발 환경 구축 — 예제

| 파일 | 책 페이지 | 내용 |
| --- | --- | --- |
| `swingup/` | 10-2 | 막대 들어 올리기 과제. 보상만 다른 `Tutorial-Cartpole-Swingup-V1`·`V2`·`V3` 등록 |
| `bench_gpu.py` | 10-3 | 공식 벤치마크를 조건별로 실행해 CSV로 모으기 (호스트명 제외) |
| `bench_3060.csv`, `bench_3090.csv` | 10-3 | 두 장비의 측정값 전체 |
| `plot_bench.py` | 10-3 | 위 CSV로 환경 수별 처리량·메모리 그림 생성 (GPU 불필요) |
| `run_sweep.py` | 10-4 | 조합표(JSON)대로 학습과 평가를 실행하고 `manifest.json` 기록 |
| `sweep_*.json` | 10-2, 10-4 | 책에서 실행한 조합표 |
| `to_mlflow.py` | 10-4 | 실험 기록을 MLflow로 옮기기 (여러 번 실행해도 중복 없음) |
| `pipeline.py` | 10-5 | 학습 → 평가 → 녹화·내보내기 → ONNX 대조. 기준을 넘지 못하면 중단 |

## 필요 환경

- Isaac Lab v3.0.0, RSL-RL 5.5.1. 벤치마크의 PhysX 조건에는 Isaac Sim 6.2.0 (`--extra isaacsim`)
- MLflow 3.19.0(10-4), ONNX Runtime 1.26.0(10-5)
- 검증 GPU: RTX 3090 24GB (Ubuntu 22.04), 벤치마크는 RTX 3060 12GB (Ubuntu 24.04)에서도 실행
- `pipeline.py`는 `06_reinforcement_learning`, `09_sim_to_real` 폴더의 스크립트를 부르므로 `examples/` 전체를 받아야 합니다

## 실행 방법

Isaac Lab 저장소와 이 저장소를 같은 상위 폴더에 받은 뒤, Isaac Lab 폴더에서 실행합니다.

```bash
cd ~/isaac/IsaacLab   # 다른 곳에 받았다면 그 경로로
X=../isaac-sim-lab-tutorial/examples/10_ai_native
export PYTHONPATH=$PWD/$X

# Train
uv run isaaclab train --rl_library rsl_rl --task Tutorial-Cartpole-Swingup-V1 \
    --external_callback swingup.register --seed 42 --run_name V1_s42

# Train + Evaluate: 조합표 실행
uv run python $X/run_sweep.py $X/sweep_example.json --out ../sweeps --parallel 3
uv run --with mlflow python $X/to_mlflow.py ../sweeps/swingup_force --db ../mlflow.db

# Train → Evaluate → Record → ONNX
uv run --extra video --with onnxruntime python $X/pipeline.py --out ../pipeline_run

# Benchmark (다른 GPU 작업이 없을 때)
uv run --extra isaacsim python $X/bench_gpu.py --out ../bench_3090.csv
uv run --with matplotlib python $X/plot_bench.py --csv $X/bench_3060.csv $X/bench_3090.csv --out bench.png
```

## 실제 결과 (2026-12-24)

막대 들어 올리기 성공률. 환경 4,096개로 학습, 1,024개로 평가(시드 7). 학습 시드 42 / 1 / 2.

| 미는 힘 | V1 | V2 | V3 |
| ---: | ---: | ---: | ---: |
| 100N | 0 / 0 / 0 | 1.000 / 1.000 / 1.000 | 0.985 / 1.000 / 1.000 |
| 50N | - | 0.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| 20N | - | 0.985 / 0.000 / 0.000 | 1.000 / 1.000 / 1.000 |
| 10N | - | 0.111 / 1.000 / 0.846 | 1.000 / 1.000 / 0.103 |
| 10N, 600반복 | - | 1.000 / 0.991 / 0.881 | 1.000 / 1.000 / 1.000 |

학습 처리량 (환경 4,096개, 30반복, 3회 평균, 천 스텝/초). 두 장비는 CPU도 다릅니다.

| 과제 | 물리 | RTX 3060 | RTX 3090 |
| --- | --- | ---: | ---: |
| CartPole | Newton | 166 | 151 |
| Go2 평지 | Newton | 93 | 127 |
| Go2 평지 | PhysX | 45 | 49 |
| Go2 험지 | Newton | 23 | 54 |

Go2 험지에서 환경 32,768개는 RTX 3060에서 메모리 부족으로 실패했습니다(16,384개는 9.5GB로 실행됨).

`pipeline.py` 기본 설정(V3, 시드 42, 300반복): 성공률 0.985, ONNX 출력 차이 3.2e-06, 전체 204초로 통과. `--max_iterations 20`으로 덜 학습하면 성공률 0.000으로 평가 단계에서 중단(종료 코드 1).
