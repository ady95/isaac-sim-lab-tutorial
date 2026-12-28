# 부록 — 예제

| 파일 | 책 페이지 | 내용 |
| --- | --- | --- |
| `cartpole_ported/` | 부록 B | Isaac Lab v2.3.2의 `direct/cartpole` 예제를 v3.0.0으로 옮긴 과제 (`Tutorial-Cartpole-Ported`) |
| `record_conditions.py` | 부록 C | 장비와 버전을 JSON으로 기록 (호스트명과 계정명 제외) |

## 필요 환경

- Isaac Lab v3.0.0, RSL-RL 5.5.1. PhysX 실행에는 Isaac Sim 6.2.0 (`--extra isaacsim`)
- 검증 GPU: RTX 3090 24GB, Ubuntu 22.04

## 실행 방법

Isaac Lab 저장소와 이 저장소를 같은 상위 폴더에 받은 뒤, Isaac Lab 폴더에서 실행합니다.

```bash
cd ~/isaac/IsaacLab   # 다른 곳에 받았다면 그 경로로
X=../isaac-sim-lab-tutorial/examples/99_appendix
export PYTHONPATH=$PWD/$X

# Train
uv run isaaclab train --rl_library rsl_rl --task Tutorial-Cartpole-Ported \
    --external_callback cartpole_ported.register --seed 42 physics=newton_mjwarp

# 측정 조건 기록
uv run python $X/record_conditions.py --out conditions.json
```

## 실제 결과 (2026-12-24)

환경 4,096개, 시드 42, 150반복의 마지막 기록입니다. 이 과제는 학습 로그에 성공률을 남기지 않아 에피소드 길이(최대 약 300)를 함께 적습니다.

| 버전 | 물리 | 평균 보상 | 평균 에피소드 길이 |
| --- | --- | ---: | ---: |
| 2.x 함수를 남긴 중간 단계 | Newton | 295.39 | 299 |
| 모두 옮긴 최종본 (`cartpole_ported`) | Newton | 295.39 | 299 |
| 모두 옮긴 최종본 (`cartpole_ported`) | PhysX | 294.81 | 299 |

## 라이선스

`cartpole_ported/`의 원본은 Isaac Lab(BSD-3-Clause)이며 저작권 표시를 파일에 남겼습니다.
