# 08. 로봇 유형별 응용 프로젝트 — 예제

| 파일 | 책 페이지 | 내용 |
| --- | --- | --- |
| `eval_lift_franka.py` | 08-1 | Franka 물체 집어 옮기기(`Isaac-Lift-Franka`) 정책을 과제의 성공 정의로 평가 (`--table_only`: 모두 테이블 위에서 시작) |
| `my_amr/` | 08-2 | 직접 만든 장애물 회피 과제 `Tutorial-AMR-Avoid` (Direct 방식, 운동학 차동 구동 + 광선 교차 LiDAR) |
| `eval_amr.py` | 08-2 | 장애물 회피 PPO 정책과 인공 퍼텐셜 필드를 같은 조건에서 평가, 경로 그림 저장 |
| `eval_locomotion.py` | 08-3, 08-4 | 속도 추종 보행 정책(Go2, H1, G1)을 넘어짐과 속도 추종 오차로 평가 |
| `gr00t_parts_eval.py` | 08-5 | GR00T N1.6 개루프 추론의 오차를 몸 부위별로 나누고 추론 시간·메모리를 측정 (Isaac-GR00T 저장소에서 실행) |

## 필요 환경

- Isaac Lab v3.0.0, Isaac Sim 6.2.0, RSL-RL 5.5.1
- 검증 GPU: RTX 3090 24GB, Ubuntu 22.04, 화면 없음(headless)
- 08-5 GR00T는 Isaac Lab과 별도 환경입니다 (Isaac-GR00T `n1.6.1-release`, 책 08-5 참고)

## 실행 방법

Isaac Lab 저장소와 이 저장소를 같은 상위 폴더에 받은 뒤, Isaac Lab 폴더에서 실행합니다. 꺾쇠(`<`, `>`)로 묶은 부분은 꺾쇠까지 지우고 자신의 값으로 바꿉니다.

```bash
cd ~/isaac/IsaacLab   # 다른 곳에 받았다면 그 경로로
export OMNI_KIT_ACCEPT_EULA=YES   # Isaac Sim 약관을 읽고 동의하는 경우
X=../isaac-sim-lab-tutorial/examples/08_robot_projects
export PYTHONPATH=$PWD/$X   # my_amr 패키지용

# 08-1 사전 학습 정책 평가 (체크포인트는 isaaclab play --checkpoint pretrained 가 내려받음)
uv run python $X/eval_lift_franka.py --checkpoint <체크포인트 경로> --table_only

# 08-2 장애물 회피 학습과 평가 (PhysX, Isaac Sim 필요)
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task Tutorial-AMR-Avoid \
    --external_callback my_amr.register --seed 42 --run_name amr_s42
uv run --extra isaacsim python $X/eval_amr.py --checkpoint logs/rsl_rl/tutorial_amr/<결과 폴더>/model_499.pt --plot ppo.png
uv run --extra isaacsim python $X/eval_amr.py --planner apf --influence 0.6 --k_rep 0.05 --plot apf.png

# 08-3 사족보행: 평지 학습, 평지 정책을 험지에서 평가
uv run isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Flat-UnitreeGo2 --seed 42 --run_name go2flat_s42
uv run python $X/eval_locomotion.py --task Isaac-Velocity-Flat-UnitreeGo2 --checkpoint <결과 폴더>/model_299.pt
uv run python $X/eval_locomotion.py --task Isaac-Velocity-Rough-UnitreeGo2 \
    --agent_task Isaac-Velocity-Flat-UnitreeGo2 --checkpoint <결과 폴더>/model_299.pt \
    env.observations.policy.height_scan=null
```

08-5 GR00T 개루프 평가는 Isaac-GR00T 저장소 폴더에서 그 저장소의 환경으로 실행합니다.

```bash
cd Isaac-GR00T   # git checkout n1.6.1-release, uv sync, uv pip install -e .
uv run python ../isaac-sim-lab-tutorial/examples/08_robot_projects/gr00t_parts_eval.py \
    --traj_ids 0 1 2 3 4 --plot gr00t_parts.png
```

## 영상 (Record)

| 영상 | 책 페이지 | 링크 |
| --- | --- | --- |
| Lift: 500반복 / 1,499반복 / 공개 정책 | 08-1 | [YouTube](https://youtu.be/dpETKrGIF7c) |
| Go2 험지 학습: 500반복 / 1,499반복 | 08-3 | [YouTube](https://youtu.be/CTp6kbbJky0) |
| Go2 평지 정책을 평지 / 험지에서 | 08-3 | [YouTube](https://youtu.be/Xjo67TSLWQo) |
| H1 평지 학습: 100반복 / 499반복 | 08-4 | [YouTube](https://youtu.be/wFX3cxLq8dc) |

녹화 명령과 체크포인트는 [manifests/media_index.yaml](../../manifests/media_index.yaml)에, 나란히 붙이는 스크립트는 [media_pipeline/compose_videos.py](../../media_pipeline/compose_videos.py)에 있습니다.
녹화는 Isaac Sim의 RTX 렌더링(`--extra isaacsim`, `--viz kit`)으로 했고 물리 엔진은 과제 기본값(Newton) 그대로입니다. Newton GL(`--viz newton_gl`)은 카메라가 고정이라 걷는 로봇이 화면 밖으로 나가므로, 보행 과제는 `env.viewer.origin_type=asset_root`로 로봇을 따라가게 했습니다. 녹화 1회 75~85초(RTX 3090, 1280×720).

## 실제 실행 결과

모두 RTX 3090 24GB, 화면 없음. 평가는 환경 1,024개, 평가 시드 7, 환경마다 첫 에피소드 하나입니다.

### 08-1 `Isaac-Lift-Franka` (Newton MuJoCo Warp)

| 정책 | 시작 조건 | 성공률 | 조기 종료 | 성공까지 평균 시간 |
| --- | --- | ---: | ---: | ---: |
| 공개 사전 학습 (15,000반복) | 기본 분포 | 0.829 | 0.003 | 2.69초 |
| 공개 사전 학습 (15,000반복) | 테이블 위 | 0.771 | 0.001 | 4.69초 |
| 직접 학습 시드 42, 500반복 | 테이블 위 | 0.006 | 0.003 | 7.54초 |
| 직접 학습 시드 42, 1,000반복 | 테이블 위 | 0.075 | 0.032 | 7.09초 |
| 직접 학습 시드 42, 1,499반복 | 테이블 위 | 0.606 | 0.013 | 5.44초 |
| 직접 학습 시드 42, 1,499반복 | 기본 분포 | 0.766 | 0.007 | 3.06초 |

학습 1,500반복 2,374초(반복당 약 1.6초), GPU 메모리 최대 약 5.2GB.

### 08-2 `Tutorial-AMR-Avoid` (PhysX, 운동학 이동)

| 방법 | 도착 | 충돌 | 시간 초과 | 도착까지 평균 시간 |
| --- | ---: | ---: | ---: | ---: |
| PPO 시드 42, 499반복 | 0.992 | 0.005 | 0.003 | 7.03초 |
| PPO 시드 1, 499반복 | 0.982 | 0.017 | 0.001 | 7.04초 |
| 퍼텐셜 필드 (influence 0.6, k_rep 0.05) | 0.895 | 0.000 | 0.105 | 9.44초 |

학습 500반복 597초(시드 1, 단독 실행).

### 08-3·08-4 속도 추종 보행 (Newton MuJoCo Warp)

성공 = 과제 기준(xy 속도 오차 < 0.5, 회전 오차 < 0.4)을 만족하고 20초 동안 넘어지지 않음.

| 정책 | 평가 지형 | 넘어짐 | 성공률 |
| --- | --- | ---: | ---: |
| Go2 평지 사전 학습 | 평지 / 험지 | 0.078 / 0.723 | 0.896 / 0.181 |
| Go2 험지 사전 학습 | 험지 | 0.484 | 0.496 |
| Go2 평지 직접 학습 300반복 (시드 42 / 1) | 평지 | 0.236 / 0.185 | 0.712 / 0.754 |
| Go2 험지 직접 학습 1,500반복 (시드 42) | 험지 | 0.019 | 0.981 |
| H1 평지 / 험지 사전 학습 | 같은 지형 | 0.001 / 0.016 | 0.999 / 0.984 |
| G1 평지 / 험지 사전 학습 | 같은 지형 | 0.022 / 0.068 | 0.978 / 0.932 |
| H1 평지 직접 학습 500반복 (시드 42) | 평지 | 0.000 | 1.000 |

학습 시간: Go2 평지 300반복 238~256초, Go2 험지 1,500반복 2,583초, H1 평지 500반복 450초.
100반복 측정의 반복당 시간과 GPU 메모리(nvidia-smi 최대): G1 평지 1.35초·1.6GB, H1 험지 1.24초·3.4GB, G1 험지 1.72초·4.0GB.

### 08-5 GR00T N1.6 3B 개루프 (GR1 데모 시연 5개)

| 부위 | 왼팔 | 오른팔 | 왼손 | 오른손 | 허리 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MSE | 0.0007 | 0.0168 | 3.5184 | 2.5961 | 0.0001 |

추론 1회(행동 8스텝): 공식 스크립트(`torch.compile`) 평균 107ms, 이 스크립트(컴파일 없음) 평균 181ms. PyTorch 최대 할당 6.34GiB. 폐루프 성공률은 재지 않았습니다.
