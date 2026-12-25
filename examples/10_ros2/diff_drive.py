"""04-5: Jetbot에 직진 속도와 회전 속도를 주고, 바퀴 속도 계산과 실제로 움직인 거리를 비교합니다. ROS 2는 쓰지 않습니다.

실행 예:
    python diff_drive.py
"""

import csv
import math
from pathlib import Path

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.app as app_utils

app_utils.enable_extension("isaacsim.robot.experimental.wheeled_robots")
simulation_app.update()

from isaacsim.robot.experimental.wheeled_robots.controllers import DifferentialController

from jetbot import DT, MAX_WHEEL_SPEED, WHEEL_BASE, WHEEL_RADIUS, Jetbot, load_world, step

OUT = Path("outputs/diff_drive")
OUT.mkdir(parents=True, exist_ok=True)
load_world(simulation_app)
jetbot = Jetbot(simulation_app)
rows = []


def drive(name: str, v: float, w: float, seconds: float, radius=WHEEL_RADIUS, base=WHEEL_BASE, limit=False) -> None:
    """v(m/s), w(rad/s)로 seconds초 동안 달리고 계산한 도착 자세와 비교한다."""
    if limit:  # 빠른 쪽 바퀴가 한계를 넘으면 v와 w를 같은 비율로 줄이고 그만큼 오래 달린다
        fastest = (abs(v) + abs(w) * base / 2) / radius
        scale = min(1.0, MAX_WHEEL_SPEED / fastest)
        v, w, seconds = v * scale, w * scale, seconds / scale
    jetbot.reset()
    step(30)
    x0, y0, yaw0 = jetbot.pose()
    wheels = DifferentialController(wheel_radius=radius, wheel_base=base).forward([v, w])
    wheels = [float(x) for x in (wheels.numpy() if hasattr(wheels, "numpy") else wheels)]
    turned, last = 0.0, yaw0
    for i in range(round(seconds / DT)):
        jetbot.set_wheels(wheels)
        step()
        x, y, yaw = jetbot.pose()
        turned += math.remainder(yaw - last, 2 * math.pi)
        last = yaw
        rows.append((name, (i + 1) * DT, x - x0, y - y0))
    angle = w * seconds
    if abs(w) > 1e-9:
        expected = (v / w * math.sin(angle), v / w * (1 - math.cos(angle)))
    else:
        expected = (v * seconds, 0.0)
    miss = math.dist(expected, (x - x0, y - y0))
    print(f"  {name}: 바퀴 {wheels[0]:6.2f}, {wheels[1]:6.2f} rad/s | 계산 ({expected[0]:.3f}, {expected[1]:.3f}) m, {math.degrees(angle):6.1f}도"
          f" | 실제 ({x - x0:.3f}, {y - y0:.3f}) m, {math.degrees(turned):6.1f}도 | 위치 차이 {100 * miss:.1f} cm")


print(f"\n바퀴 관절: {jetbot.robot.dof_names}")
for title, radius, base in (("공개 예제에서 쓰는 치수", 0.03, 0.1125), ("충돌 형상에서 잰 치수", WHEEL_RADIUS, WHEEL_BASE)):
    print(f"\n[{title}] 바퀴 반지름 {radius} m, 바퀴 사이 거리 {base} m")
    drive("직진", 0.2, 0.0, 5.0, radius, base)
    drive("제자리 회전", 0.0, 1.0, 5.0, radius, base)
    drive("원 그리기", 0.2, 0.5, 8.0, radius, base)
print("\n[바퀴의 최고 속도를 넘는 명령] 잰 치수로")
drive("빠른 원", 0.4, 2.0, 3.0)
drive("비율을 지켜 줄임", 0.4, 2.0, 3.0, limit=True)
with open(OUT / "paths.csv", "w", newline="", encoding="utf8") as f:
    csv.writer(f).writerows([("name", "time_s", "x", "y"), *rows])
print(f"저장 위치: {OUT / 'paths.csv'}")
simulation_app.close()
