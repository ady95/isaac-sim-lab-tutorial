# 02. USD, 물리, 로봇 모델 (책 03-1 ~ 03-4, 03-6)

장면 파일을 조립하고, 물리 설정을 비교하고, 로봇을 변환해 작업 셀까지 만드는 예제입니다.

| 파일 | 책 | 내용 | GPU |
| --- | --- | --- | --- |
| `usd_scene.py` | 03-1 | 탁자 파일 하나를 세 번 참조해 방 만들기 | 불필요 |
| `render_usd.py` | 03-1 | USD 파일을 열어 이미지 한 장 저장 | RTX |
| `physics_props.py` | 03-2 | 충돌 형상, 마찰, 반발, 물리 간격, 솔버 비교 | RTX |
| `simple_arm.urdf`, `import_robot.py` | 03-3 | URDF·MJCF를 USD로 변환하고 점검 | RTX |
| `joint_drive.py`, `plot_damping.py` | 03-4 | 강성, 감쇠, 최대 힘에 따른 관절 응답 | RTX (그래프는 불필요) |
| `workcell/` | 03-6 | Franka 작업 셀 조립과 점검 | 조립은 불필요, 점검은 RTX |

## 필요한 것

- Isaac Sim 6.2.0, Python 3.12 (설치 방법은 책 02-2)
- `check_workcell.py`는 처음 실행할 때 Franka USD를 인터넷에서 받습니다

## 실행

```bash
export OMNI_KIT_ACCEPT_EULA=YES   # 약관을 읽고 동의하는 경우
python usd_scene.py
python physics_props.py
python import_robot.py            # --robot franka, --robot ant, --file 내로봇.urdf
python joint_drive.py             # import_robot.py를 먼저 실행
python plot_damping.py
cd workcell && python build_workcell.py && python check_workcell.py
```

`import_robot.py`를 다시 실행하면 `simple_arm_1`처럼 새 폴더가 생깁니다. `outputs/robots`의 이전 결과를 지우고 실행하세요.
`build_workcell.py`를 실행할 때 로봇 주소를 열 수 없다는 경고가 나오지만 정상입니다. Isaac Sim에서 열면 나타납니다.

## 실제 결과

조건: Isaac Sim 6.2.0, PhysX(CPU). Ubuntu 24.04(RTX 3060 12GB)와 Windows 11(RTX 3090 24GB)에서 같은 값이 나왔습니다.

| 실험 | 결과 |
| --- | --- |
| 컵과 공 | `convexHull`은 컵 위(0.500 m), `convexDecomposition`은 컵 안(0.145 m) |
| 20도 경사, 마찰 0.2 | 측정 0.759 m, 이론 0.756 m |
| 반발 0.9(공)와 0(바닥) | 측정 0.204 m, 이론 0.203 m (두 값의 평균 사용) |
| 두께 2 cm 벽, 초속 20 m 공 | 1/240초까지 통과, 1/480초부터 막힘. CCD를 켜면 모두 막힘 |
| 1 kg 셋 위에 100 kg | 위치 반복 16회 이하 무너짐, 32회 서 있음 |
| 강성 100으로 수평 유지 | 측정 2.83도 처짐, 이론 2.81도 |
| 작업 셀 5초 점검 | 큐브 차이 0.00 mm, 관절 최대 오차 0.050도 |

RTX 3060의 실행 시간은 스크립트마다 15~32초입니다(재실행 기준).

## 라이선스

`simple_arm.urdf`는 이 저장소에서 만든 모델입니다. Franka와 개미 로봇은 Isaac Sim 설치본의 파일을 읽어 쓰며, 저장소에 복사해 두지 않았습니다.
