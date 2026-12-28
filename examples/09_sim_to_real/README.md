# 09. Sim-to-Real 및 학습 모델 배포 — 예제

| 파일 | 책 페이지 | 내용 |
| --- | --- | --- |
| `eval_robustness.py` | 09-1, 09-2, 09-4 | Go2 보행 정책을 마찰·질량·잡음·지연·밀기·물리 엔진을 바꿔 평가. `--dump_obs`로 정책 입력 기록 |
| `robustness_results.csv` | 09-1, 09-2 | 무작위화 3조건 정책의 평가값 전체 (91건) |
| `plot_robustness.py` | 09-2 | 위 CSV로 비교 그림 생성 (GPU 불필요) |
| `infer_onnx.py` | 09-3 | ONNX 정책의 출력 일치와 CPU 추론 시간 확인 |
| `policy_node.py` | 09-5 | ONNX 정책을 실행하는 ROS 2 노드 |
| `replay_check.py` | 09-5 | 시뮬레이션 기록을 토픽으로 재생해 노드의 명령을 대조하는 가짜 로봇 |

## 필요 환경

- Isaac Lab v3.0.0, RSL-RL 5.5.1. PhysX 평가(09-4)에는 Isaac Sim 6.2.0 (`--extra isaacsim`)
- 검증 GPU: RTX 3090 24GB, Ubuntu 22.04, 화면 없음(headless)
- 09-5: ROS 2 Jazzy (Docker 이미지 `ros:jazzy`), ONNX Runtime

## 실행 방법

Isaac Lab 저장소와 이 저장소를 같은 상위 폴더에 받은 뒤, Isaac Lab 폴더에서 실행합니다. 꺾쇠(`<`, `>`)로 묶은 부분은 꺾쇠까지 지우고 자신의 값으로 바꿉니다.

```bash
cd ~/isaac/IsaacLab   # 다른 곳에 받았다면 그 경로로
X=../isaac-sim-lab-tutorial/examples/09_sim_to_real
T=Isaac-Velocity-Flat-UnitreeGo2

# Train: 기본 무작위화 (다른 조건의 명령은 책 09-2)
uv run isaaclab train --rl_library rsl_rl --task $T --seed 42 --run_name dr_default_s42 agent.max_iterations=1000

# Evaluate: 한 번에 한 조건
uv run python $X/eval_robustness.py --task $T --checkpoint <결과 폴더>/model_999.pt --friction 0.4
uv run python $X/eval_robustness.py --task $T --checkpoint <결과 폴더>/model_999.pt --delay_steps 2

# Newton에서 학습한 정책을 PhysX에서 평가 (관절·몸체 순서를 맞춰야 함)
uv run --extra isaacsim python $X/eval_robustness.py --task $T --checkpoint <결과 폴더>/model_999.pt \
    --friction 0.8 physics=isaacsim_physx \
    env.scene.robot.joint_ordering=mjwarp env.scene.robot.body_ordering=mjwarp

# ONNX 추론 비교 (exported/ 폴더는 isaaclab play 가 만듦)
uv run python $X/eval_robustness.py --task $T --checkpoint <결과 폴더>/model_999.pt --num_envs 64 --dump_obs obs.npy
uv run --with onnxruntime python $X/infer_onnx.py --onnx <결과 폴더>/exported/policy.onnx \
    --jit <결과 폴더>/exported/policy.pt --obs obs.npy
```

ROS 2 노드 대조는 책 09-5의 컨테이너 명령을 따릅니다.

## 실제 결과 (2026-12-24)

환경 1,024개, 평가 시드 7, 첫 에피소드 20초. 성공 = 과제의 속도 추종 기준 + 넘어지지 않음. 값은 학습 시드 42 / 시드 1.

| 평가 조건 | 무작위화 없음 | 기본 | 넓음 |
| --- | ---: | ---: | ---: |
| 기준 (마찰 1.0) | 0.981 / 0.974 | 0.976 / 0.968 | 0.985 / 0.985 |
| 마찰 0.4 | 0.618 / 0.540 | 0.742 / 0.814 | 0.986 / 0.953 |
| 마찰 0.2 | 0.054 / 0.029 | 0.139 / 0.155 | 0.696 / 0.575 |
| 지연 2스텝 (40ms) | 0.008 / 0.013 | 0.243 / 0.160 | 0.408 / 0.254 |

| 이전 (마찰 0.8, 기본 무작위화) | 순서 안 맞춤 | 순서 맞춤 |
| --- | ---: | ---: |
| Newton → PhysX | 0.000 / 0.000 | 0.985 / 0.979 |
| PhysX → Newton | 0.000 / 0.001 | 0.607 / 0.591 |

- ONNX와 TorchScript의 출력 차이 최대 1.67e-06, 추론 중앙값 21.9us (Core i7-5820K, 스레드 1개)
- ROS 2 노드의 목표 각도와 시뮬레이션의 차이 최대 5.36e-07 rad (199스텝)
- 기본 조건 시드 1은 첫 학습이 763반복에서 발산으로 멈춰 다시 실행한 결과입니다 (원인 미확인)

## 주의

- Newton(MuJoCo Warp)은 접촉한 두 물체의 마찰 중 큰 값을 씁니다. 지면 마찰(기본 1.0)을 낮추지 않으면 로봇 마찰을 1.0 아래로 바꿔도 효과가 없습니다. `eval_robustness.py`는 Newton일 때 지면 마찰을 0.01로 낮춥니다.
- `policy_node.py`는 학습용 예제이며 실제 로봇에서 시험하지 않았습니다. 비상 정지 등 안전 기능이 없습니다.
