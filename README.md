# Isaac Sim·Isaac Lab 따라하기 — 예제 코드

위키독스 책 「Isaac Sim·Isaac Lab 따라하기」의 실습 코드 저장소입니다.

## 책 소개

<a href="https://wikidocs.net/book/22527"><img src="cover/book-cover.png" alt="「Isaac Sim·Isaac Lab 따라하기」 책 표지" width="300"></a>

Isaac Sim 6와 Isaac Lab 3로 로봇 시뮬레이션과 Physical AI 개발을 따라 해 보는 실습서입니다.

**책 구매**

- YES24: 준비중
- 교보문고: 준비중
- 위키독스: [https://wikidocs.net/book/22527](https://wikidocs.net/book/22527)

## 기준 버전

| 구성 요소 | 버전 |
| --- | --- |
| Isaac Lab | 3.0.0 |
| Isaac Sim | 6.2.0 |
| Python | 3.12 |

Isaac Lab 3.0.0 릴리스 노트의 대상 조합(PyTorch 2.11 + CUDA 13.0, NVIDIA Warp 1.17, Newton 1.6.1, RSL-RL 5.5.1)을 따릅니다. 각 예제의 README에는 실제로 실행해 확인한 버전과 GPU를 적습니다.

## 폴더 구성

| 폴더 | 책 | 내용 |
| --- | --- | --- |
| `examples/01_isaac_sim_basics` | 02장 | Isaac Sim 켜기, 상자 낙하 |
| `examples/02_usd_and_physics` | 03장 | USD 장면, 물리 설정, 로봇 변환, 작업 셀 |
| `examples/03_robot_control` | 04-1 ~ 04-4 | 관절 제어, 역기구학, 경로 계획, Pick & Place |
| `examples/04_sensors` | 03-5 | 카메라, 라이다, 접촉 센서 |
| `examples/05_isaac_lab_basics` | 05장 | 병렬 환경의 텐서 상태, 정책 평가 |
| `examples/06_reinforcement_learning` | 06장 | CartPole 환경 만들기, 평가, 로그 분석 |
| `examples/07_imitation_learning` | 07장 | 시연 데이터, 합성데이터, 방법 비교 |
| `examples/08_robot_projects` | 08장 | 로봇팔, 이동로봇, 보행, GR00T |
| `examples/09_sim_to_real` | 09장 | 강건성 평가, ONNX 추론, ROS 2 정책 노드 |
| `examples/10_ai_native` | 10장 | 막대 들어 올리기, GPU 벤치마크, 실험 자동화 |
| `examples/10_ros2` | 04-5 | 이동로봇과 ROS 2 연동 |
| `examples/99_appendix` | 부록 | 2.x 코드 이전, 측정 조건 기록 |
| `media_pipeline/`, `manifests/` | - | 비교 영상 합성 도구, 이미지와 영상을 만든 조건 |

폴더 번호는 05장부터 책의 장 번호와 같습니다. 02~04장의 예제는 위 표에서 찾으세요.

## 예제마다 적는 것

- 실행 명령
- 필요한 GPU (VRAM)
- 검증한 버전
- 예상 결과와 실제 실행 결과

## 참고

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
- [Isaac Sim](https://github.com/isaac-sim/IsaacSim)
