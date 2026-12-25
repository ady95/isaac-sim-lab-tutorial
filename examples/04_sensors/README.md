# 04. 센서 (책 03-5)

같은 장면을 카메라, 라이다, 접촉 센서로 재고 정답과 비교하는 예제입니다.

## 필요한 것

- Isaac Sim 6.2.0, Python 3.12, RTX GPU
- 라이다 예제 모델을 받기 위한 인터넷 연결

## 실행

```bash
export OMNI_KIT_ACCEPT_EULA=YES   # 약관을 읽고 동의하는 경우
python sensors.py
python plot_sensors.py            # GPU 불필요, matplotlib 필요
```

결과는 `outputs/sensors`에 저장됩니다: `rgb.png`, `depth.png`, `depth.npy`, `lidar.csv`, `contact.csv`, `sensors.png`

## 실제 결과

조건: Isaac Sim 6.2.0, RTX 3060 12GB(Ubuntu 24.04)와 RTX 3090 24GB(Windows 11). RTX 3060에서 29초

```text
[카메라] 화면 한가운데 거리 1.8000 m (정답 1.8 m)
[라이다] 앞 1.8000 m, 표준편차 0.9 mm (정답 1.8 m)
[접촉] 2 kg 상자, 무게 19.62 N
  1/60초: 최대   353.3 N, 정지 뒤 19.62 N, 충격량 5.60 N·s
  1/240초: 최대   853.8 N, 정지 뒤 19.62 N, 충격량 5.60 N·s
  1/960초: 최대  5356.3 N, 정지 뒤 19.60 N, 충격량 5.60 N·s
```
