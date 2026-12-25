# 01. Isaac Sim 기초 (책 02장)

Isaac Sim을 화면 없이 켜고, 상자를 떨어뜨려 높이와 이미지를 기록하는 예제입니다.

| 파일 | 책 | 내용 |
| --- | --- | --- |
| `hello_app.py` | 02-4 실습 1 | 앱을 켜고 버전을 출력한 뒤 종료 |
| `falling_cube.py` | 02-4 실습 2~3, 02-5 | 낙하 높이(CSV)와 이미지 3장 저장, 이론값과 비교 |

## 필요한 것

- Isaac Sim 6.2.0, Python 3.12 (설치 방법은 책 02-2)
- RT 코어가 있는 NVIDIA GPU. 공식 최소 사양은 RTX 4080 16GB이며, 아래 표의 두 GPU에서 실행을 확인했습니다

## 실행

```bash
export OMNI_KIT_ACCEPT_EULA=YES   # 약관을 읽고 동의하는 경우
python hello_app.py
python falling_cube.py            # 창 없이 실행
python falling_cube.py --gui      # 창을 띄워 실행
```

옵션: `--height`(시작 높이, m), `--seconds`(시뮬레이션 시간, s), `--out`(저장 폴더)

## 실제 결과

조건: Isaac Sim 6.2.0, PhysX, 상자 한 변 0.5 m, 시작 높이 2 m, 물리 간격 1/60초

```text
이론 낙하 시간: 0.597 s
측정 낙하 시간: 0.600 s
마지막 높이: 0.2500 m (상자 절반 크기 0.25 m)
```

| 장비 | 재실행 시간 |
| --- | ---: |
| RTX 3060 12GB, Ubuntu 24.04 | 20초 |
| RTX 3060 12GB, 공식 컨테이너 | 47초 |
| RTX 3090 24GB, Windows 11 | 22초 |

첫 실행은 셰이더를 준비하느라 몇 분이 걸릴 수 있습니다. 스크립트가 오류로 멈춰도 종료 코드가 0일 수 있으니 결과 파일이 생겼는지 확인하세요.
