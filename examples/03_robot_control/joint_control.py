"""04-1: Franka 팔을 위치, 속도, 토크로 제어하고 게인과 제어 주기의 영향을 잽니다.

실행 예:
    python joint_control.py
"""

import csv
import math
from pathlib import Path

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import numpy as np
from isaacsim.core.simulation_manager import SimulationManager

from cell import ARM, ARMATURE, arm_positions, follow_target, load_cell, reset, start
from franka_kinematics import READY

DT = 1.0 / 240.0
GOAL = READY + np.radians([30, 10, 0, 20, 0, 0, 0])
OUT = Path("outputs/joint_control")
OUT.mkdir(parents=True, exist_ok=True)

load_cell(simulation_app, DT)
robot = start(simulation_app)
kp, kd = (g.numpy()[0][:7].astype(float) for g in robot.get_dof_gains())
limit = robot.get_dof_max_efforts().numpy()[0][:7].astype(float)
print(f"\n관절: {robot.dof_names[:7]}")
print(f"강성 {kp.round(0)}, 감쇠 {kd.round(0)}\n최대 토크 {limit} Nm")


def velocities() -> np.ndarray:
    return robot.get_dof_velocities().numpy()[0][:7].astype(float)


def gravity_torque() -> np.ndarray:
    return robot.get_dof_gravity_compensation_forces().numpy()[0][:7].astype(float)


def restore() -> None:
    """위치 제어로 되돌리고 준비 자세로 옮긴다."""
    robot.set_dof_gains(kp, kd, dof_indices=ARM)
    reset(robot)
    SimulationManager.step()


def settle_time(track: np.ndarray, goal: float, start_angle: float) -> float:
    """움직일 거리의 2% 안에 자리 잡은 시각."""
    outside = np.nonzero(abs(track - goal) > 0.02 * abs(goal - start_angle))[0]
    return (outside[-1] + 1) * DT if len(outside) else 0.0


print("\n[1] 위치 제어: 목표를 한 번에 주기와 2초에 걸쳐 나눠 주기")
rows = []
for name, seconds in (("한 번에", 0.0), ("2초에 걸쳐", 2.0)):
    restore()
    track, speed = [], []
    for i in range(round(4.0 / DT)):
        s = min(1.0, (i + 1) * DT / seconds) if seconds else 1.0
        s = s * s * (3 - 2 * s)  # 처음과 끝에서 천천히 움직이게 한다
        robot.set_dof_position_targets(READY + s * (GOAL - READY), dof_indices=ARM)
        SimulationManager.step()
        track.append(arm_positions(robot))
        speed.append(velocities())
        rows.append((name, (i + 1) * DT, math.degrees(track[-1][0]), math.degrees(speed[-1][0])))
    track = np.array(track)
    print(f"  {name}: 4초 뒤 최대 오차 {np.degrees(abs(track[-1] - GOAL)).max():.3f}도, "
          f"관절 1 최고 속도 {np.degrees(np.abs(speed)[:, 0].max()):.0f}도/s, "
          f"관절 1 지나침 {max(0, np.degrees(track[:, 0].max() - GOAL[0])):.2f}도, "
          f"자리 잡은 시각 {settle_time(track[:, 0], GOAL[0], READY[0]):.2f}초")
with open(OUT / "position.csv", "w", newline="", encoding="utf8") as f:
    csv.writer(f).writerows([("mode", "time_s", "angle_deg", "speed_deg_s"), *rows])

print("\n[2] 속도 제어: 강성을 0으로 두고 관절 1에 20도/s를 2초 동안 준다")
restore()
robot.set_dof_gains(np.zeros(7), kd, dof_indices=ARM)
command = np.radians([20.0, 0, 0, 0, 0, 0, 0])
for _ in range(round(2.0 / DT)):
    robot.set_dof_velocity_targets(command, dof_indices=ARM)
    SimulationManager.step()
moved = np.degrees(arm_positions(robot) - READY)
print(f"  관절 1 속도 {math.degrees(velocities()[0]):.2f}도/s, 돌아간 각도 {moved[0]:.2f}도 (기대 40도)")
print(f"  속도 목표가 0인 나머지 관절이 중력에 밀린 각도: 최대 {abs(moved[1:]).max():.3f}도")

print("\n[3] 토크 제어: 강성과 감쇠를 0으로 두고 토크를 직접 준다")


def run_torque(controller, seconds: float, every: int = 1) -> np.ndarray:
    """controller()가 돌려준 토크를 every 스텝마다 새로 계산해 넣고 관절 각도 기록을 돌려준다."""
    restore()
    robot.set_dof_gains(np.zeros(7), np.zeros(7), dof_indices=ARM)
    track = []
    for i in range(round(seconds / DT)):
        if i % every == 0:
            torque = np.clip(controller(), -limit, limit)
        robot.set_dof_efforts(torque, dof_indices=ARM)
        SimulationManager.step()
        track.append(arm_positions(robot))
    return np.array(track)


def pd_torque() -> np.ndarray:
    """오차에서 원하는 관절 가속도를 정하고, 질량 행렬을 곱해 토크로 바꾼 뒤 중력 토크를 더한다."""
    acceleration = 100.0 * (GOAL - arm_positions(robot)) - 20.0 * velocities()
    mass = robot.get_mass_matrices().numpy()[0][:7, :7].astype(float) + ARMATURE * np.eye(7)
    return mass @ acceleration + gravity_torque()


track = run_torque(lambda: np.zeros(7), 1.0)
print(f"  토크 0: 1초 뒤 최대 {np.degrees(abs(track[-1] - READY)).max():.1f}도 무너짐")
restore()
print(f"  준비 자세의 중력 토크: {gravity_torque().round(2)} Nm")
track = run_torque(gravity_torque, 3.0)
print(f"  중력 보상만: 3초 뒤 최대 {np.degrees(abs(track[-1] - READY)).max():.3f}도 움직임")
track = run_torque(pd_torque, 4.0)
print(f"  PD + 중력 보상: 4초 뒤 최대 오차 {np.degrees(abs(track[-1] - GOAL)).max():.3f}도, "
      f"자리 잡은 시각 {settle_time(track[:, 0], GOAL[0], READY[0]):.2f}초")

print("\n[4] 게인: 같은 목표(한 번에 주기)에 대한 관절 1의 응답과 처짐")
rows = []
for scale in (1.0, 0.1, 0.02):
    for ratio in (1.0, 0.1):
        restore()
        robot.set_dof_gains(kp * scale, kd * scale * ratio, dof_indices=ARM)
        track = []
        for i in range(round(4.0 / DT)):
            robot.set_dof_position_targets(GOAL, dof_indices=ARM)
            SimulationManager.step()
            track.append(arm_positions(robot))
            rows.append((f"{scale}/{ratio}", (i + 1) * DT, math.degrees(track[-1][0])))
        track = np.array(track)
        print(f"  강성 x{scale:<4} 감쇠 x{scale * ratio:<5.3g}: 최대 오차 {np.degrees(abs(track[-1] - GOAL)).max():6.3f}도, "
              f"지나침 {max(0, np.degrees(track[:, 0].max() - GOAL[0])):5.2f}도, "
              f"자리 잡은 시각 {settle_time(track[:, 0], GOAL[0], READY[0]):.2f}초")
with open(OUT / "gains.csv", "w", newline="") as f:
    csv.writer(f).writerows([("gain", "time_s", "angle_deg"), *rows])

print("\n[5] 제어 주기: 물리는 240 Hz로 두고 명령을 새로 주는 빈도만 바꾼다")
print("  명령 빈도   사인 궤적 추종 오차(위치 목표만 / 속도 목표도)   토크 PD 제어의 마지막 1초 최대 오차")
for every in (1, 4, 8, 12, 24):
    rms = []
    for with_velocity in (False, True):
        restore()
        errors, previous = [], READY
        for i in range(round(4.0 / DT)):
            if i % every == 0:  # 진폭 0.3 rad, 주기 2초
                wave = READY + np.eye(7)[0] * 0.3 * math.sin(math.pi * (i + every) * DT)
                if with_velocity:
                    follow_target(robot, wave, previous, every * DT)
                else:
                    robot.set_dof_position_targets(wave, dof_indices=ARM)
                previous = wave
            SimulationManager.step()
            errors.append(arm_positions(robot)[0] - 0.3 * math.sin(math.pi * (i + 1) * DT))
        rms.append(math.degrees(np.sqrt(np.mean(np.square(errors[240:])))))
    track = run_torque(pd_torque, 4.0, every)
    print(f"  {240 // every:4d} Hz     {rms[0]:6.3f}도 / {rms[1]:6.3f}도"
          f"                  {np.degrees(abs(track[-240:] - GOAL)).max():7.3f}도")

simulation_app.close()
