"""USD 파일을 열어 지정한 시점에서 이미지 한 장을 저장합니다. 조명이 없는 파일에는 조명과 바닥을 임시로 더합니다.

실행 예:
    python render_usd.py outputs/usd_scene/room.usda --eye 1.5 -4 2.2 --target 1.5 0 0.4
    python render_usd.py outputs/cups.usda --seconds 2 --eye 3.75 -5 4 --target 3.75 0 0
"""

import argparse
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("usd", type=Path)
parser.add_argument("--eye", type=float, nargs=3, default=[2.0, 2.0, 1.5])
parser.add_argument("--target", type=float, nargs=3, default=[0.0, 0.0, 0.3])
parser.add_argument("--seconds", type=float, default=0.0, help="찍기 전에 물리를 진행할 시간 (s)")
parser.add_argument("--focal", type=float, default=24.0, help="초점 거리 (mm). 작을수록 넓게 보인다")
parser.add_argument("--out", type=Path, default=Path("outputs/render.png"))
args = parser.parse_args()

simulation_app = SimulationApp({"headless": True, "width": 1280, "height": 720})

import isaacsim.core.experimental.utils.stage as stage_utils
import omni.timeline
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.rtx import CameraSensor
from PIL import Image
from pxr import Gf, UsdGeom, UsdLux

_, stage = stage_utils.open_stage(str(args.usd.resolve()))  # 연 파일은 저장하지 않으므로 바뀌지 않는다
SimulationManager.setup_simulation(dt=1.0 / 120.0, device="cpu")

if not any(p.HasAPI(UsdLux.LightAPI) for p in stage.Traverse()):
    UsdLux.DomeLight.Define(stage, "/Render_Sky").CreateIntensityAttr(250.0)
    sun = UsdLux.DistantLight.Define(stage, "/Render_Sun")
    sun.AddRotateXYZOp().Set(Gf.Vec3f(35.0, 25.0, 0.0))
    sun.CreateIntensityAttr(700.0)
    floor = UsdGeom.Cube.Define(stage, "/Render_Floor")  # 충돌체가 없는, 보기용 바닥
    floor.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.011))
    floor.AddScaleOp().Set(Gf.Vec3f(20.0, 20.0, 0.01))
    floor.GetDisplayColorAttr().Set([Gf.Vec3f(0.45, 0.47, 0.5)])

camera = UsdGeom.Camera.Define(stage, "/Render_ShotCamera")
look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*args.eye), Gf.Vec3d(*args.target), Gf.Vec3d(0, 0, 1))
camera.AddTransformOp().Set(look.GetInverse())
camera.CreateFocalLengthAttr(args.focal)
camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
sensor = CameraSensor("/Render_ShotCamera", resolution=(720, 1280), annotators=["rgb"])

while stage_utils.is_stage_loading():
    simulation_app.update()
omni.timeline.get_timeline_interface().play()
frames = 0
while frames < 60 or SimulationManager.get_simulation_time() < args.seconds:
    simulation_app.update()
    frames += 1
args.out.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(sensor.get_data("rgb")[0].numpy()[..., :3]).save(args.out)
print(f"저장 위치: {args.out}")
simulation_app.close()
