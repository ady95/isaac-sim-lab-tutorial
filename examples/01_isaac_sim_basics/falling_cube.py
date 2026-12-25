"""02-4 실습 2~3: 바닥 위에 상자를 떨어뜨리고, 높이 기록(CSV)과 이미지를 저장합니다.

실행 예:
    python falling_cube.py                # 화면 없이 실행
    python falling_cube.py --gui          # 창을 띄워 실행
"""

import argparse
import csv
import math
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true", help="Isaac Sim 창을 띄운다")
parser.add_argument("--height", type=float, default=2.0, help="상자 중심의 시작 높이 (m)")
parser.add_argument("--seconds", type=float, default=2.0, help="시뮬레이션할 시간 (s)")
parser.add_argument("--out", type=Path, default=Path("outputs/falling_cube"))
args = parser.parse_args()

simulation_app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})

# 여기서부터는 앱이 켜진 뒤에만 가져올 수 있는 모듈입니다.
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.timeline
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube, DistantLight, DomeLight, GroundPlane
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
from PIL import Image

DT = 1.0 / 60.0
SIZE = 0.5
GRAVITY = 9.81

# 1. 장면 만들기
stage_utils.create_new_stage()
GroundPlane("/World/GroundPlane", positions=[0.0, 0.0, 0.0])
light = DistantLight("/World/Light", orientations=[0.9239, 0.3827, 0.0, 0.0])
light.set_intensities(900.0)
DomeLight("/World/Sky").set_intensities(300.0)
cube = Cube("/World/Cube", sizes=SIZE, positions=[0.0, 0.0, args.height])
material = PreviewSurfaceMaterial("/World/Materials/Orange")
material.set_input_values("diffuseColor", [0.8, 0.2, 0.02])
cube.apply_visual_materials(material)

# 2. 물리 속성 붙이기: 강체(중력을 받음) + 충돌체(바닥에 부딪힘)
body = RigidPrim("/World/Cube", masses=1.0)
GeomPrim("/World/Cube", apply_collision_apis=True)

# 3. 카메라: 14 m 뒤, 3 m 높이에서 상자를 8도 내려다본다
pitch = math.radians(90.0 - 8.0)
camera = CameraSensor(
    RtxCamera("/World/Camera", positions=[0.0, -14.0, 3.0],
              orientations=[math.cos(pitch / 2), math.sin(pitch / 2), 0.0, 0.0]),
    resolution=(720, 1280),
    annotators=["rgb"],
)


def height() -> float:
    positions, _ = body.get_world_poses()
    return float(positions.numpy()[0][2])


def save_image(name: str) -> None:
    data, _ = camera.get_data("rgb")
    if data is None:
        raise RuntimeError("카메라 영상이 아직 준비되지 않았습니다")
    args.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(data.numpy()[..., :3]).save(args.out / name)


# 4. 카메라는 재생 중에만 영상을 낸다. 중력을 끈 채 재생해 첫 영상을 기다린다
SimulationManager.set_physics_dt(DT)
omni.timeline.get_timeline_interface().play()
simulation_app.update()
body.set_enabled_gravities([False])
for _ in range(100):
    simulation_app.update()
    if camera.get_data("rgb")[0] is not None:
        break
save_image("1_start.png")

# 5. 중력을 켜서 떨어뜨리고, 매 스텝 높이를 기록한다
body.set_world_poses(positions=[0.0, 0.0, args.height])
body.set_velocities([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
body.set_enabled_gravities([True])
start = SimulationManager.get_simulation_time()
rows = [(0.0, height())]
shots = {"2_falling.png": 0.45, "3_landed.png": args.seconds}
while rows[-1][0] < args.seconds - DT / 2:
    simulation_app.update()
    now = SimulationManager.get_simulation_time() - start
    rows.append((now, height()))
    for name in [n for n, t in shots.items() if now >= t - DT / 2]:
        save_image(name)
        del shots[name]

with open(args.out / "height.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["time_s", "height_m"])
    writer.writerows(rows)

# 6. 이론값과 비교
theory = math.sqrt(2.0 * (args.height - SIZE / 2.0) / GRAVITY)
landed = next((t for t, z in rows if z <= SIZE / 2.0 + 0.01), None)
print(f"이론 낙하 시간: {theory:.3f} s", flush=True)
print(f"측정 낙하 시간: {landed:.3f} s" if landed else "아직 바닥에 닿지 않음", flush=True)
print(f"마지막 높이: {rows[-1][1]:.4f} m (상자 절반 크기 {SIZE / 2.0} m)", flush=True)
print(f"저장 위치: {args.out}", flush=True)

simulation_app.close()
