# 06. 강화학습을 이용한 로봇 학습 — 예제

| 파일 | 책 페이지 | 내용 |
| --- | --- | --- |
| `eval_checkpoint.py` | 06-3, 06-2, 06-5 | 학습 체크포인트(model_N.pt)를 고정한 조건에서 평가. 생존율, 직립 성공률, 평균 막대 각도 출력 |
| `my_cartpole/` | 06-4 새로운 학습 환경 직접 만들기 | 막대가 넘어지면 끝나는 CartPole 과제 `Tutorial-Cartpole-Upright` (Isaac Lab 밖에서 등록) |
| `read_tb.py` | 06-6 학습 결과 분석 및 평가 | TensorBoard 기록을 몇 반복 간격의 표로 출력 |

## 실행 방법

Isaac Lab 저장소(v3.0.0)와 이 저장소를 같은 상위 폴더에 받은 뒤, Isaac Lab 폴더에서 실행합니다. 꺾쇠(`<`, `>`)로 묶은 부분은 꺾쇠까지 지우고 자신의 값으로 바꿉니다.

```bash
cd ~/isaac/IsaacLab   # 다른 곳에 받았다면 그 경로로

# 학습 (Train)
uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole --seed 42 --run_name base_s42

# 평가 (Evaluate): 체크포인트 여러 개를 한 번에. 설정 덮어쓰기는 --checkpoint 앞에 둡니다
D=logs/rsl_rl/cartpole/<시각>_base_s42
uv run python ../isaac-sim-lab-tutorial/examples/06_reinforcement_learning/eval_checkpoint.py \
    --task Isaac-Cartpole --checkpoint $D/model_0.pt $D/model_50.pt $D/model_100.pt $D/model_149.pt

# 직접 만든 과제 학습과 평가
export PYTHONPATH=$PWD/../isaac-sim-lab-tutorial/examples/06_reinforcement_learning
uv run isaaclab train --rl_library rsl_rl --task Tutorial-Cartpole-Upright \
    --external_callback my_cartpole.register --seed 42 --run_name custom_s42
uv run python ../isaac-sim-lab-tutorial/examples/06_reinforcement_learning/eval_checkpoint.py \
    --task Tutorial-Cartpole-Upright --register my_cartpole --checkpoint <결과 폴더>/model_149.pt

# TensorBoard 기록 읽기
uv run python ../isaac-sim-lab-tutorial/examples/06_reinforcement_learning/read_tb.py $D --every 10

# 녹화 (Record): Isaac Sim 없이
uv run --extra video isaaclab play --rl_library rsl_rl --task Isaac-Cartpole --num_envs 16 \
    --video --video_length 300 --viz newton_gl --checkpoint $D/model_149.pt
```

- 평가 조건: 환경 1,024개, 평가 시드 7, 행동은 정책의 평균(무작위 없음), 환경마다 첫 에피소드 하나.
- 직립 성공: 시간 초과까지 버티고, 마지막 1초 동안 막대 각도가 계속 ±0.2rad 안.
- Isaac Sim을 같은 환경에 설치했다면 실행 전에 `OMNI_KIT_ACCEPT_EULA=YES`를 설정합니다 (책 05-3 참고).

## 필요 GPU

CUDA를 지원하는 NVIDIA GPU. CartPole 4,096개 환경 학습은 RTX 3090에서 GPU 메모리 약 0.5GB였습니다 (05-2 측정). VRAM 12GB 이하 GPU에서는 아직 확인하지 않았습니다.

## 검증 버전과 실제 실행 결과

Isaac Lab 3.0.0, Newton 1.6.1, RSL-RL 5.5.1, TensorBoard 2.21.0, Ubuntu 22.04, RTX 3090 24GB, 2026-12-20.
과제 `Isaac-Cartpole`, 환경 4,096개, 150회 반복, 시드 42 / 1 / 2. 마지막 체크포인트의 직립 성공률:

| 조건 | 덮어쓰기 | 직립 성공률 |
| --- | --- | --- |
| 기본 | - | 1.000 / 0.993 / 1.000 |
| 관측에서 속도 제거 | `env.observations.policy.joint_vel_rel=null` | 0.056 / 0.073 / 0.188 |
| 힘 1/5 | `env.actions.joint_effort.scale=20.0` | 0.996 / 0.008 / 0.986 |
| 막대 감점 제거 | `env.rewards.pole_pos.weight=0.0` | 0.000 / 0.000 / 0.000 (생존율은 1.000) |
| 생존 보상 제거 | `env.rewards.alive.weight=0.0 env.rewards.terminating.weight=0.0` | 0.399 / 0.054 / 0.011 |
| 학습률 0.01 고정 | `agent.algorithm.learning_rate=1e-2 agent.algorithm.schedule=fixed` | 1.000 / 1.000 / 1.000 |
| 학습률 0.00001 고정 | `agent.algorithm.learning_rate=1e-5 agent.algorithm.schedule=fixed` | 0.000 / 0.000 / 0.104 |
| 연속 수집 4스텝 | `agent.num_steps_per_env=4` | 0.000 / 0.003 / 0.956 |
| 환경 256개 | `--num_envs 256` | 1.000 / 0.989 / 0.958 |
| 직접 만든 과제 | `--task Tutorial-Cartpole-Upright` | 1.000 / 1.000 / 1.000 |

직접 만든 과제는 `physics=isaacsim_physx`로도 시드 42에서 직립 성공률 1.000을 확인했습니다 (`uv run --extra isaacsim`).

## 주의

- 보상 매니저는 가중치가 0인 보상 항을 계산하지 않습니다. 지표 전용 항에서 매 스텝 상태를 저장하려면 종료 항처럼 매번 계산되는 곳에 두어야 합니다 (`my_cartpole/mdp.py` 주석 참고).
- 녹화 영상과 체크포인트는 이 저장소에 커밋하지 않습니다.
