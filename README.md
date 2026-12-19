# Isaac Sim·Isaac Lab 따라하기 — 예제 코드

위키독스 책 「Isaac Sim·Isaac Lab 따라하기」의 실습 코드 저장소입니다.

- 책: [https://wikidocs.net/book/22527](https://wikidocs.net/book/22527)

> 책과 함께 준비 중인 저장소입니다. 아래 폴더는 책의 장이 공개되는 순서대로 채워집니다.

## 기준 버전

| 구성 요소 | 버전 |
| --- | --- |
| Isaac Lab | 3.0.0 |
| Isaac Sim | 6.2.0 |
| Python | 3.12 |

Isaac Lab 3.0.0 릴리스 노트의 대상 조합(PyTorch 2.11 + CUDA 13.0, NVIDIA Warp 1.17, Newton 1.6.1, RSL-RL 5.5.1)을 따릅니다. 각 예제의 README에는 실제로 실행해 확인한 버전과 GPU를 적습니다.

## 폴더 구성

| 폴더 | 내용 |
| --- | --- |
| `examples/` | 장별 단위 예제 (`01_isaac_sim_basics` ~ `11_policy_deployment`) |
| `projects/` | 핵심 프로젝트 6개 (CartPole, Pick & Place, 이동로봇, 사족보행, 휴머노이드, 합성데이터) |
| `benchmarks/` | 물리 백엔드, GPU, 학습 방식 비교 실험 |
| `media_pipeline/`, `media_templates/`, `manifests/` | 실습 이미지·영상 자동 생성 도구와 미디어 목록 |
| `configs/`, `scripts/`, `docker/` | 공통 설정, 실행 스크립트, 컨테이너 구성 |
| `assets/` | 로봇 모델과 환경 에셋 |
| `experiments/`, `tests/`, `docs/` | 실험 기록, 테스트, 보조 문서 |

## 예제마다 적는 것

- 실행 명령
- 필요한 GPU (VRAM)
- 검증한 버전
- 예상 결과와 실제 실행 결과

## 참고

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
- [Isaac Sim](https://github.com/isaac-sim/IsaacSim)
