# 05. Isaac Lab 3.0 시작하기 — 예제

| 파일 | 책 페이지 | 내용 |
| --- | --- | --- |
| `tensor_state.py` | 05-4 병렬 시뮬레이션과 GPU 가속 | 병렬 환경의 상태를 텐서로 읽고 쓰기, 환경 스텝 처리량 측정 |
| `eval_policy.py` | 05-6 PhysX와 Newton 비교 실습 | 학습된 정책을 같은 조건(또는 다른 물리 백엔드)에서 평가 |

## 실행 방법

Isaac Lab 저장소(v3.0.0)와 이 저장소를 같은 상위 폴더에 받은 뒤, Isaac Lab 폴더에서 실행합니다.

```bash
cd ~/isaac/IsaacLab   # 다른 곳에 받았다면 그 경로로
uv run python ../isaac-sim-lab-tutorial/examples/05_isaac_lab_basics/tensor_state.py --num_envs 1024 physics=newton_mjwarp
```

- `--device cpu`를 주면 같은 예제를 CPU에서 실행합니다.
- Isaac Sim을 같은 환경에 설치했다면 실행 전에 `OMNI_KIT_ACCEPT_EULA=YES`를 설정합니다 (책 05-3 참고).

## 필요 GPU

CUDA를 지원하는 NVIDIA GPU. 환경 65,536개에서도 GPU 메모리 사용량은 약 1.1GB였습니다 (RTX 3090 측정). VRAM 12GB 이하 GPU에서는 아직 확인하지 않았습니다.

## 검증 버전과 실제 실행 결과

Isaac Lab 3.0.0, Newton 1.6.1, Warp 1.17.0, PyTorch 2.11.0+cu130, Ubuntu 22.04, RTX 3090 24GB, 2026-12-20.

| 환경 수 | 장치 | 300스텝 소요 | 초당 환경 스텝 |
| ---: | --- | ---: | ---: |
| 256 | GPU | 1.29초 | 59,730 |
| 256 | CPU (6코어) | 12.46초 | 6,162 |
| 1,024 | GPU | 1.47~1.55초 | 198,320~209,668 |
| 1,024 | CPU (6코어) | 16.73초 | 18,357 |
| 4,096 | GPU | 2.08~2.09초 | 586,927~590,768 |
| 16,384 | GPU | 2.30~2.40초 | 2,050,438~2,137,513 |
| 65,536 | GPU | 2.89~2.93초 | 6,716,363~6,814,103 |

무작위 행동으로 환경만 진행한 값이며 정책 학습 시간은 포함하지 않습니다.
