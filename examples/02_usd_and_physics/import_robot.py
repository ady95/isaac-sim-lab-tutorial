"""03-3: URDF 또는 MJCF 로봇을 USD로 변환하고, 관절·질량·충돌 형상을 점검합니다.

실행 예:
    python import_robot.py                       # 연습용 2관절 팔 (simple_arm.urdf)
    python import_robot.py --robot franka        # Isaac Sim에 들어 있는 Franka URDF
    python import_robot.py --robot ant           # Isaac Sim에 들어 있는 MJCF 개미 로봇
    python import_robot.py --file my_robot.urdf  # 내 로봇
"""

import argparse
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--robot", choices=["simple_arm", "franka", "ant"], default="simple_arm")
parser.add_argument("--file", type=Path, help="변환할 URDF(.urdf) 또는 MJCF(.xml) 파일")
parser.add_argument("--out", type=Path, default=Path("outputs/robots"))
args = parser.parse_args()

simulation_app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.timeline
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Usd, UsdPhysics

for name in ("isaacsim.asset.importer.urdf", "isaacsim.asset.importer.mjcf"):
    app_utils.enable_extension(name)
simulation_app.update()

from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig


def source_file() -> Path:
    if args.file:
        return args.file.resolve()
    if args.robot == "simple_arm":
        return Path(__file__).resolve().parent / "simple_arm.urdf"
    if args.robot == "franka":
        root = Path(app_utils.get_extension_path("isaacsim.asset.importer.urdf"))
        return root / "data/urdf/robots/franka_description/robots/panda_arm_hand.urdf"
    return Path(app_utils.get_extension_path("isaacsim.asset.importer.mjcf")) / "data/mjcf/nv_ant.xml"


def convert(source: Path) -> str:
    out = str(args.out.resolve())
    if source.suffix == ".xml":
        return MJCFImporter(MJCFImporterConfig(mjcf_path=str(source), usd_path=out)).import_mjcf()
    config = URDFImporterConfig(
        urdf_path=str(source),
        usd_path=out,
        fix_base=True,  # 받침을 세계에 고정한다. 이동 로봇은 False
        # package://franka_description/... 주소를 실제 폴더로 바꿔 준다
        ros_package_paths=[{"name": source.parent.parent.name, "path": str(source.parent.parent)}],
    )
    return URDFImporter(config).import_urdf()


source = source_file()
usd_path = convert(source)
print(f"\n원본: {source.name}\nUSD: {Path(usd_path).relative_to(args.out.resolve())}")

# 변환한 파일을 새 장면에 넣고 점검한다
stage_utils.create_new_stage()
SimulationManager.setup_simulation(dt=1.0 / 120.0, device="cpu")
# 물리 정보는 Physics라는 변형(variant) 안에 있다. 고르지 않으면 모양만 있는 로봇이 된다
stage_utils.add_reference_to_stage(usd_path, "/World/Robot", variants=[("Physics", "physx")])
stage = stage_utils.get_current_stage()

colliders = {}
for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"), Usd.TraverseInstanceProxies()):
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        mesh = UsdPhysics.MeshCollisionAPI(prim)
        kind = mesh.GetApproximationAttr().Get() if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else prim.GetTypeName()
        colliders[str(kind)] = colliders.get(str(kind), 0) + 1

robot = Articulation("/World/Robot")
omni.timeline.get_timeline_interface().play()
simulation_app.update()

masses = robot.get_link_masses().numpy()[0]
lower, upper = (x.numpy()[0] for x in robot.get_dof_limits())
stiffness, damping = (x.numpy()[0] for x in robot.get_dof_gains())
effort = robot.get_dof_max_efforts().numpy()[0]
print(f"링크 {robot.num_links}개, 움직이는 관절 {robot.num_dofs}개, 전체 질량 {masses.sum():.3f} kg")
print(f"충돌 형상: {colliders}")
print(f"{'관절':24s}{'하한':>8s}{'상한':>8s}{'최대 힘':>9s}{'강성':>9s}{'감쇠':>9s}")
for i, name in enumerate(robot.dof_names):
    limit = f"{effort[i]:.1f}" if effort[i] < 1e30 else "제한 없음"
    print(f"{name:26s}{lower[i]:9.3f}{upper[i]:9.3f}{limit:>11s}{stiffness[i]:11.2f}{damping[i]:11.2f}")

simulation_app.close()
