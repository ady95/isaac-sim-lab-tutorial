# 10. 이동로봇과 ROS 2 (책 04-5)

Jetbot의 차동 구동을 재고, ROS 2로 카메라 영상을 내보내고 속도 명령을 받는 예제입니다.

| 파일 | 내용 | 실행하는 곳 |
| --- | --- | --- |
| `jetbot.py` | 바닥과 Jetbot 장면 (다른 스크립트가 불러 씀) | |
| `diff_drive.py` | 명령한 속도와 실제 이동 거리 비교. ROS 2 불필요 | Isaac Sim (RTX) |
| `sim_bridge.py` | `/clock`, `/odom`, `/camera/image_raw` 발행, `/cmd_vel` 구독 | Isaac Sim (RTX) |
| `follow_ball.py` | 영상에서 빨간 공을 찾아 따라가는 ROS 2 노드 | ROS 2 Jazzy |
| `plot_track.py` | 이동 자취 그림 | matplotlib, GPU 불필요 |

## 필요한 것

- Isaac Sim 6.2.0, Python 3.12. Jetbot USD는 처음 실행할 때 인터넷에서 받습니다
- `follow_ball.py`: Ubuntu 24.04와 ROS 2 Jazzy

## 실행

```bash
export OMNI_KIT_ACCEPT_EULA=YES   # 약관을 읽고 동의하는 경우
python diff_drive.py
```

ROS 2 연동은 터미널 두 개를 씁니다.

```bash
# 터미널 1: 시뮬레이터 (ROS 2를 source하지 않은 터미널)
source ~/isaac/isaacsim/env_isaacsim/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES   # 약관을 읽고 동의하는 경우
export ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH=$(python -c "import isaacsim, pathlib; print(pathlib.Path(isaacsim.__file__).parent / 'exts/isaacsim.ros2.core/jazzy/lib')")
export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
python sim_bridge.py --seconds 40

# 터미널 2: "준비 완료"가 나온 뒤
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
python3 follow_ball.py
```

`sim_bridge.py --timeout 0`은 명령이 끊겨도 멈추지 않는 비교용 설정입니다. 실물 로봇에는 쓰지 마세요.

## 실제 결과

조건: Isaac Sim 6.2.0, PhysX(CPU), 물리 간격 1/60초. `diff_drive.py`는 RTX 3090(Windows 11), ROS 2 연동은 RTX 3060(Ubuntu 24.04, Jazzy)에서 쟀습니다. Windows에서의 ROS 2 연동은 확인하지 않았습니다.

| 실험 | 결과 |
| --- | --- |
| 1 m 직진 | 예제 치수(0.03, 0.1125 m) 1.117 m, 잰 치수(0.0335, 0.1204 m) 1.001 m |
| 바퀴 한계를 넘는 원 (0.4 m/s, 2 rad/s, 3초) | 그대로 57.0 cm 차이, 비율을 지켜 줄이면 0.1 cm |
| 빨간 공 찾아가기 | 공 중심 0.37 m 앞에서 멈춤 |
| 받은 토픽 빈도 | 영상 50.1 Hz, 주행 거리 50.1 Hz (시뮬레이션 25초에 실제 29.3초) |
| 출발 5초 뒤 노드 종료 | 안전장치 있음 (0.85, 0.32)에서 멈춤, 없음 (3.00, 2.09)까지 계속 달림 |
