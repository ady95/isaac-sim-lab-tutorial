"""03-4: 2관절 팔의 강성, 감쇠, 최대 힘을 바꿔 가며 응답을 잽니다. 먼저 import_robot.py를 실행해야 합니다.

실행 예:
    python import_robot.py
    python joint_drive.py
"""

import argparse
import csv
import math
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--robot", type=Path, default=Path("outputs/robots/simple_arm/simple_arm.usda"))
parser.add_argument("--out", type=Path, default=Path("outputs/joint_drive"))
args = parser.parse_args()
if not args.robot.exists():
    raise SystemExit(f"{args.robot}이 없습니다. python import_robot.py를 먼저 실행하세요")

simulation_app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.stage as stage_utils
import omni.timeline
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.simulation_manager import SimulationManager

DT = 1.0 / 240.0
GRAVITY = 9.81
# 팔을 수평으로 뻗었을 때 어깨에 걸리는 중력 토크: 질량 x 중력가속도 x 무게중심까지의 거리
GRAVITY_TORQUE = 1.0 * GRAVITY * 0.2 + 0.5 * GRAVITY * 0.6

stage_utils.create_new_stage()
SimulationManager.setup_simulation(dt=DT, device="cpu")
stage_utils.add_reference_to_stage(str(args.robot.resolve()), "/World/Arm", variants=[("Physics", "physx")])
arm = Articulation("/World/Arm")
omni.timeline.get_timeline_interface().play()
simulation_app.update()
SHOULDER, ELBOW = (arm.dof_names.index(name) for name in ("shoulder", "elbow"))


def run(stiffness: float, damping: float, start: float, target: float, seconds: float = 3.0, max_effort: float = 50.0):
    """어깨를 start에서 target까지 움직이고 (시각, 각도) 기록을 돌려준다. 팔꿈치는 단단히 고정해 둔다."""
    arm.set_dof_gains([stiffness, 5000.0], [damping, 200.0], dof_indices=[SHOULDER, ELBOW])
    arm.set_dof_max_efforts([max_effort, 1000.0], dof_indices=[SHOULDER, ELBOW])
    arm.set_dof_positions([start, 0.0], dof_indices=[SHOULDER, ELBOW])
    arm.set_dof_velocities([0.0, 0.0], dof_indices=[SHOULDER, ELBOW])
    arm.set_dof_position_targets([target, 0.0], dof_indices=[SHOULDER, ELBOW])
    track = [(0.0, start)]
    for i in range(round(seconds / DT)):
        SimulationManager.step()
        track.append(((i + 1) * DT, float(arm.get_dof_positions().numpy()[0][SHOULDER])))
    return track


print(f"\n관절: {arm.dof_names}, 수평으로 뻗었을 때 어깨의 중력 토크 {GRAVITY_TORQUE:.2f} Nm")

print("\n[1] 강성: 수평(0도)을 유지하라고 했을 때 처지는 각도")
print("  강성(Nm/rad)   측정      중력 토크 / 강성")
for stiffness in (20.0, 50.0, 100.0, 500.0, 2000.0):
    sag = run(stiffness, 2.0 * math.sqrt(stiffness * 0.24), 0.0, 0.0)[-1][1]
    print(f"  {stiffness:8.0f}     {math.degrees(sag):6.2f}도   {math.degrees(GRAVITY_TORQUE / stiffness):6.2f}도")

print("\n[2] 감쇠: 중력을 끄고 0도에서 5도로 움직이기, 강성 200")
arm.set_link_enabled_gravities([False])
rows = []
for damping in (1.0, 4.0, 14.0, 60.0):
    track = run(200.0, damping, 0.0, math.radians(5.0), seconds=4.0)
    rows += [(damping, t, math.degrees(q)) for t, q in track]
    overshoot = max(0.0, max(math.degrees(q) for _, q in track) - 5.0)
    settle = next((t + DT for t, q in reversed(track) if abs(math.degrees(q) - 5.0) > 0.25), 0.0)
    print(f"  감쇠 {damping:4.0f}: 지나친 각도 {overshoot:4.2f}도, 목표의 5% 안에 자리 잡은 시각 {settle:.2f}초")
arm.set_link_enabled_gravities([True])

print("\n[3] 최대 힘: 강성 2000으로 3초 동안 수평 유지, 가장 많이 처진 각도")
for max_effort in (50.0, 6.0, 4.0):
    track = run(2000.0, 40.0, 0.0, 0.0, max_effort=max_effort)
    print(f"  최대 {max_effort:4.0f} Nm: {max(math.degrees(q) for _, q in track):6.2f}도")

args.out.mkdir(parents=True, exist_ok=True)
with open(args.out / "damping.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["damping", "time_s", "angle_deg"])
    writer.writerows(rows)
print(f"저장 위치: {args.out / 'damping.csv'}")

simulation_app.close()
