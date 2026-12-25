"""03-5: 같은 장면을 카메라, 라이다, 접촉 센서로 재고 정답과 비교합니다.

실행 예:
    python sensors.py
"""

import argparse
import csv
import math
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, default=Path("outputs/sensors"))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

simulation_app = SimulationApp({"headless": True, "width": 1280, "height": 720})

import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.timeline
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube, DistantLight, DomeLight, GroundPlane
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.physics import Contact, ContactSensor
from isaacsim.sensors.experimental.rtx import (
    CameraSensor,
    Lidar,
    LidarSensor,
    RtxCamera,
    parse_generic_model_output_data,
)
from PIL import Image

DT = 1.0 / 60.0

# 1. 장면: 원점을 둘러싼 벽 네 개와 상자 세 개. 떨어지는 상자 하나에는 접촉 센서를 단다
stage_utils.create_new_stage()
SimulationManager.setup_simulation(dt=DT, device="cpu")
GroundPlane("/World/Ground", positions=[0.0, 0.0, 0.0])
DistantLight("/World/Light", orientations=[0.9239, 0.3827, 0.0, 0.0]).set_intensities(900.0)
DomeLight("/World/Sky").set_intensities(400.0)


def add_block(name: str, center: list, size: list, color: list) -> None:
    path = f"/World/{name}"
    block = Cube(path, sizes=1.0, scales=size, positions=center)
    material = PreviewSurfaceMaterial(f"/World/Materials/{name}")
    material.set_input_values("diffuseColor", color)
    block.apply_visual_materials(material)
    GeomPrim(path, apply_collision_apis=True)


add_block("WallFront", [4.05, 0.0, 0.75], [0.1, 6.0, 1.5], [0.6, 0.6, 0.6])
add_block("WallBack", [-2.05, 0.0, 0.75], [0.1, 6.0, 1.5], [0.6, 0.6, 0.6])
add_block("WallLeft", [1.0, 3.05, 0.75], [6.2, 0.1, 1.5], [0.6, 0.6, 0.6])
add_block("WallRight", [1.0, -3.05, 0.75], [6.2, 0.1, 1.5], [0.6, 0.6, 0.6])
add_block("Red", [2.0, 0.0, 0.4], [0.4, 0.4, 0.8], [0.8, 0.05, 0.05])
add_block("Green", [3.0, 1.2, 0.5], [0.5, 0.5, 1.0], [0.05, 0.5, 0.1])
add_block("Blue", [2.6, -1.3, 0.3], [0.6, 0.6, 0.6], [0.05, 0.15, 0.8])

Cube("/World/Drop", sizes=0.2, positions=[1.0, -2.0, 0.5])
drop = RigidPrim("/World/Drop", masses=2.0)
GeomPrim("/World/Drop", apply_collision_apis=True)

# 2. 센서: 카메라와 라이다는 0.5 m 높이에서 +X를 바라본다
FORWARD = [0.5, 0.5, -0.5, -0.5]  # 카메라는 자기 -Z 쪽을 보므로 +X를 향하게 돌린다
camera = CameraSensor(
    RtxCamera("/World/Camera", positions=[0.0, 0.0, 0.5], orientations=FORWARD),
    resolution=(480, 640),
    annotators=["rgb", "distance_to_image_plane"],
)
lidar = LidarSensor(
    Lidar.create("/World/Lidar", config="Example_Rotary_2D", positions=[0.0, 0.0, 0.5]),
    annotators=["generic-model-output"],
)
camera_prim = stage_utils.get_current_stage().GetPrimAtPath("/World/Camera")
camera_prim.GetAttribute("focalLength").Set(12.0)  # 기본값보다 짧게 해서 넓게 본다
camera_prim.GetAttribute("clippingRange").Set((0.05, 100.0))  # 기본값은 1 m보다 가까운 것을 잘라 낸다
contact = ContactSensor(Contact.create("/World/Drop/contact"))

# 3. 재생하며 카메라와 라이다의 첫 결과를 기다린다
omni.timeline.get_timeline_interface().play()
scan = None
for i in range(200):
    simulation_app.update()
    if i < 30:
        continue  # 첫 영상은 덜 완성되어 있으므로 버린다
    raw = lidar.get_data("generic-model-output")[0]
    if raw is not None and camera.get_data("distance_to_image_plane")[0] is not None:
        scan = parse_generic_model_output_data(raw)
        if scan.numElements > 100_000:
            break

# 카메라: 색과 거리
rgb = camera.get_data("rgb")[0].numpy()[..., :3]
depth = camera.get_data("distance_to_image_plane")[0].numpy().reshape(480, 640)
Image.fromarray(rgb).save(args.out / "rgb.png")
np.save(args.out / "depth.npy", depth)
near, far = 0.3, 4.5
gray = 255 * (1.0 - np.clip((depth - near) / (far - near), 0.0, 1.0))
Image.fromarray(gray.astype(np.uint8)).save(args.out / "depth.png")  # 가까울수록 밝다
print(f"\n[카메라] 화면 한가운데 거리 {depth[240, 320]:.4f} m (정답 1.8 m)")

# 라이다: 방위각(도), 고도각(도), 거리(m)로 들어온다
azimuth, distance = np.array(scan.x), np.array(scan.z)
print(f"[라이다] 한 바퀴에 {scan.numElements:,}점")
for angle, truth in ((0.0, 1.8), (90.0, 3.0), (180.0, 2.0), (-90.0, 3.0)):
    offset = (azimuth - angle + 180.0) % 360.0 - 180.0
    near_points = distance[np.abs(offset) < 0.5]
    print(f"  {angle:4.0f}도 방향: 평균 {near_points.mean():.4f} m, 표준편차 {1000 * near_points.std():.1f} mm (정답 {truth} m)")
with open(args.out / "lidar.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["x_m", "y_m"])
    for a, d in zip(np.radians(azimuth[::200]), distance[::200]):
        writer.writerow([f"{d * math.cos(a):.4f}", f"{d * math.sin(a):.4f}"])

# 접촉 센서: 2 kg 상자를 0.4 m 높이에서 떨어뜨린다. 물리 간격을 바꿔 충격의 최댓값을 비교한다
print("[접촉] 2 kg 상자, 무게 19.62 N")
rows = []
for hz in (60, 240, 960):
    omni.timeline.get_timeline_interface().stop()  # 물리 간격은 정지 상태에서만 바꿀 수 있다
    simulation_app.update()
    SimulationManager.set_physics_dt(1.0 / hz)
    omni.timeline.get_timeline_interface().play()
    simulation_app.update()
    drop.set_world_poses(positions=[1.0, -2.0, 0.5], orientations=[1.0, 0.0, 0.0, 0.0])
    drop.set_velocities([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    forces = []
    for i in range(hz):
        SimulationManager.step()
        forces.append(float(contact.get_data()["force"]))
        rows.append((hz, (i + 1) / hz, forces[-1]))
    impulse = sum(f / hz for f in forces[: hz // 2]) - 19.62 * (0.5 - math.sqrt(2 * 0.4 / 9.81))
    print(f"  1/{hz}초: 최대 {max(forces):7.1f} N, 정지 뒤 {forces[-1]:.2f} N, 충격량 {impulse:.2f} N·s")
with open(args.out / "contact.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["hz", "time_s", "force_n"])
    writer.writerows(rows)
print(f"저장 위치: {args.out}")

simulation_app.close()
