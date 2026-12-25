"""03-6: 작업 셀을 열어 5초 동안 돌리고, 물체와 로봇이 제자리에 있는지 확인한 뒤 이미지를 저장합니다.

실행 예:
    python build_workcell.py
    python check_workcell.py          # 창 없이 점검
    python check_workcell.py --gui    # 창을 띄워 둘러보기
"""

import argparse
import math
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--cell", type=Path, default=Path("outputs/workcell/workcell.usda"))
parser.add_argument("--gui", action="store_true")
args = parser.parse_args()
if not args.cell.exists():
    raise SystemExit(f"{args.cell}이 없습니다. python build_workcell.py를 먼저 실행하세요")

simulation_app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})

import isaacsim.core.experimental.utils.stage as stage_utils
import omni.timeline
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.rtx import CameraSensor
from PIL import Image

DT = 1.0 / 120.0
READY = [0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741, 0.04, 0.04]  # 팔을 접고 손을 편 준비 자세

opened, _ = stage_utils.open_stage(str(args.cell.resolve()))
while stage_utils.is_stage_loading():
    simulation_app.update()
SimulationManager.setup_simulation(dt=DT, device="cpu")

robot = Articulation("/World/Robot")
cubes = RigidPrim("/World/Cube_.*")
camera = CameraSensor("/World/Camera", resolution=(720, 1280), annotators=["rgb"])

planned = cubes.get_world_poses()[0].numpy().copy()  # 재생하기 전, 파일에 적힌 자리
omni.timeline.get_timeline_interface().play()
simulation_app.update()
robot.set_dof_positions(READY)
robot.set_dof_velocities([0.0] * robot.num_dofs)
robot.set_dof_position_targets(READY)
cubes.set_world_poses(positions=planned + [0.0, 0.0, 0.05])  # 5 cm 위에서 떨어뜨려 본다
cubes.set_velocities([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
SimulationManager.step(steps=round(5.0 / DT))
settled = cubes.get_world_poses()[0].numpy()

print("\n큐브를 5 cm 위에서 떨어뜨리고 5초 뒤")
for path, a, b in zip(cubes.paths, planned, settled):
    print(f"  {path}: 높이 {b[2]:.4f} m, 계획한 자리와의 차이 {1000 * math.dist(a, b):.2f} mm")
q = robot.get_dof_positions().numpy()[0]
print(f"  로봇 관절의 최대 오차: {math.degrees(max(abs(a - b) for a, b in zip(q[:7], READY))):.3f}도")

for _ in range(60):  # 화면이 안정될 때까지 갱신한다
    simulation_app.update()
data, _ = camera.get_data("rgb")
image = args.cell.with_name("workcell.png")
Image.fromarray(data.numpy()[..., :3]).save(image)
print(f"저장 위치: {image}")

while args.gui and simulation_app.is_running():
    simulation_app.update()
simulation_app.close()
