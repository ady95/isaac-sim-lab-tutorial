# 07. 모방학습과 로봇 학습 데이터 — 예제

| 파일 | 책 페이지 | 내용 |
| --- | --- | --- |
| `inspect_dataset.py` | 07-1 | 시연 HDF5 파일의 구조, 시연 길이, 성공 표시 출력 (`--tree`로 첫 시연의 트리) |
| `replay_check.py` | 07-1 | 기록된 초기 상태에서 기록된 행동을 다시 넣어, 로봇·큐브 상태가 기록과 얼마나 다른지 비교 |
| `make_subset.py` | 07-3 | 시연 파일에서 앞의 N개만 새 파일로 복사 (데이터 양 비교용) |
| `sdg_cubes.py` | 07-4 | Replicator로 큐브 탐지용 합성데이터(RGB, 깊이, 분할, 2D 박스) 생성 |
| `show_sdg.py` | 07-4 | 합성데이터 한 프레임을 RGB+박스, 깊이, 분할 세 칸으로 저장 |
| `train_detector.py` | 07-4 | 합성데이터로 Faster R-CNN(MobileNetV3) 미세조정, 클래스별 AP@0.5 평가 |
| `eval_lift.py` | 07-5 | Lift 과제에서 강화학습 체크포인트와 공식 상태 기계를 같은 기준으로 평가 |

## 필요 환경

- Isaac Lab v3.0.0, Isaac Sim 6.2.0 (`--extra isaacsim`), 모방학습은 `--extra mimic` (robomimic 0.4.0)
- `mimic` extra 설치에 CMake가 필요합니다 (`sudo apt install cmake build-essential`)
- 검증 GPU: RTX 3090 24GB, Ubuntu 22.04, 화면 없음(headless)

## 실행 방법

Isaac Lab 저장소와 이 저장소를 같은 상위 폴더에 받은 뒤, Isaac Lab 폴더에서 실행합니다. 꺾쇠(`<`, `>`)로 묶은 부분은 꺾쇠까지 지우고 자신의 값으로 바꿉니다.

```bash
cd ~/isaac/IsaacLab   # 다른 곳에 받았다면 그 경로로
export OMNI_KIT_ACCEPT_EULA=YES   # Isaac Sim 약관을 읽고 동의하는 경우
X=../isaac-sim-lab-tutorial/examples/07_imitation_learning
U="uv run --extra isaacsim --extra mimic"

# 07-1 사전 녹화 데이터 받기와 확인
mkdir -p datasets
curl -o datasets/dataset.hdf5 https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Mimic/franka_stack_datasets/dataset.hdf5
$U python $X/inspect_dataset.py datasets/dataset.hdf5 --tree
$U python $X/replay_check.py --task Isaac-Stack-Cube-Franka-IK-Rel-Mimic-v0 --dataset_file datasets/dataset.hdf5

# 07-2 BC 학습 (Train)과 평가 (Evaluate)
$U python scripts/imitation_learning/robomimic/train.py --task IsaacContrib-Stack-Cube-Franka-IK-Rel \
    --algo bc --epochs 1000 --name human10 --dataset datasets/dataset.hdf5
$U python scripts/imitation_learning/robomimic/play.py --task IsaacContrib-Stack-Cube-Franka-IK-Rel \
    --num_rollouts 50 --horizon 800 --checkpoint <결과 폴더>/models/model_epoch_1000.pth

# 07-3 Mimic 주석, 생성, 부분 집합
$U python scripts/imitation_learning/isaaclab_mimic/annotate_demos.py --task Isaac-Stack-Cube-Franka-IK-Rel-Mimic-v0 \
    --auto --device cpu --input_file datasets/dataset.hdf5 --output_file datasets/annotated_dataset_cpu.hdf5
$U python scripts/imitation_learning/isaaclab_mimic/generate_dataset.py --num_envs 200 --generation_num_trials 1000 \
    --input_file datasets/annotated_dataset_cpu.hdf5 --output_file datasets/generated_dataset.hdf5
$U python $X/make_subset.py datasets/generated_dataset.hdf5 datasets/gen_100.hdf5 --num_demos 100

# 07-4 합성데이터와 탐지 모델
uv run --extra isaacsim python $X/sdg_cubes.py --out datasets/sdg_train_rand --frames 1000 --seed 0
uv run --extra isaacsim python $X/sdg_cubes.py --out datasets/sdg_test_rand --frames 200 --seed 100
uv run python $X/show_sdg.py datasets/sdg_train_rand --frame 1 --out sdg_frame1.png
uv run python $X/train_detector.py --train datasets/sdg_train_rand --test datasets/sdg_test_rand --epochs 10

# 07-5 Lift 과제: 강화학습과 상태 기계
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task IsaacContrib-Lift-Cube-Franka --seed 42 --run_name lift_s42
uv run --extra isaacsim python $X/eval_lift.py --checkpoint <결과 폴더>/model_1499.pt
uv run --extra isaacsim python $X/eval_lift.py --state_machine
```

## 실제 실행 결과

RTX 3090 24GB, Ubuntu 22.04, PhysX, headless, Isaac Lab v3.0.0 / Isaac Sim 6.2.0 기준 측정값입니다. 시간에는 GPU를 다른 작업과 함께 쓴 구간이 일부 섞여 있어 참고값입니다.

### 07-2·07-3 큐브 쌓기 BC (robomimic 0.4.0)

평가: `play.py` 50번, horizon 800, 평가 시드 101. 학습 설정은 같고 데이터만 다릅니다.

| 학습 데이터 | 시연 수 | 500에포크 | 1000에포크 |
| --- | ---: | ---: | ---: |
| 사람 시연 | 10 | 0/50 | 0/50 |
| Mimic 생성 | 100 | 4/50 | 2/50 |
| Mimic 생성 | 300 | 27/50 | 23/50 |
| Mimic 생성 | 1,003 | 44/50 | 38/50 |

- Mimic 주석(`--auto`): GPU 장치에서 1/10(212초), CPU 장치에서 2/10(94초) 성공
- 생성: 원본 시연 2개 → 시도 3,253번 중 1,003개 성공(30.8%), 환경 200개, 96분
- BC 학습: 1000에포크 36~47분, GPU 메모리 약 3.1~3.9GB (학습 시드 1개)

### 07-4 합성데이터와 탐지 모델

- 생성: 1,000프레임 249.9초, 200프레임 56.4초 (첫 실행은 셰이더 컴파일로 374초)
- Faster R-CNN(MobileNetV3) 10에포크 미세조정, mAP@0.5

| 학습 데이터 | 무작위 평가 | 고정 평가 | 범위 밖 평가(`--hard`) |
| --- | ---: | ---: | ---: |
| 카메라·조명 무작위화 | 1.000 | 1.000 | 0.991 |
| 카메라·조명 고정 | 0.993 | 1.000 | 0.907 |

### 07-5 Lift 과제 (환경 1,024개, 평가 시드 7)

| 대상 | 들어 올림(10cm) | 성공률 | 낙하율 | 성공까지 평균 시간 |
| --- | ---: | ---: | ---: | ---: |
| 공식 상태 기계 | 0.871 | 0.592 | 0.009 | 2.46초 |
| PPO 시드 42, 1499반복 | 0.165 | 0.000 | 0.374 | - |
| PPO 시드 1, 1499반복 | 0.817 | 0.000 | 0.985 | - |

- PPO는 과제 기본 설정(환경 4,096개, 1,500반복)으로 시드당 41~43분, GPU 메모리 약 3GB
- 두 시드 모두 100·300·500·1000·1499반복 체크포인트의 성공률이 0이었습니다. 학습 로그에서 큐브가 테이블 밖으로 떨어져 끝난 에피소드가 98%였고, 목표까지 거리는 0.27m에서 0.80m로 늘었습니다. 큐브를 쳐 올려 `lifting_object` 보상만 받는 정책입니다(책 07-5 참고)
