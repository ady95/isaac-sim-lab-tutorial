"""03-6: layout.json에 적힌 치수로 작업 셀(탁자, 상자, 큐브, 로봇)을 조립합니다. 앱을 켜지 않습니다.

실행 예:
    python build_workcell.py                  # outputs/workcell/ 아래에 USD 파일 네 개
    python build_workcell.py --layout my.json
"""

import argparse
import json
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

ASSETS = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2"
FRANKA = f"{ASSETS}/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
CUBE_SIZE, CUBE_MASS = 0.05, 0.1


def new_stage(path: Path, root: str) -> Usd.Stage:
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(1000000)  # 범위가 없으면 재생 시간이 흐르지 않는다는 경고가 나온다
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    return stage


def add_material(stage: Usd.Stage, path: str, color: tuple, roughness: float, friction: float) -> UsdShade.Material:
    """보이는 재질(색, 거칠기)과 물리 재질(마찰)을 한 Prim에 함께 담는다."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(friction)
    physics.CreateDynamicFrictionAttr(friction)
    physics.CreateRestitutionAttr(0.0)
    return material


def add_box(stage: Usd.Stage, path: str, size: tuple, center: tuple, material: UsdShade.Material) -> Usd.Prim:
    box = UsdGeom.Cube.Define(stage, path)
    box.GetSizeAttr().Set(1.0)
    box.AddTranslateOp().Set(Gf.Vec3d(*center))
    box.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(material)
    return box.GetPrim()


def make_table(path: Path, table: dict) -> None:
    """윗면이 z = 0이 되도록 탁자를 만든다."""
    stage = new_stage(path, "/Table")
    wood = add_material(stage, "/Table/Materials/Wood", (0.45, 0.3, 0.17), 0.6, 0.6)
    metal = add_material(stage, "/Table/Materials/Metal", (0.25, 0.25, 0.27), 0.4, 0.6)
    (sx, sy, sz), height = table["size"], table["height"]
    add_box(stage, "/Table/Top", (sx, sy, sz), (0, 0, -sz / 2), wood)
    leg = height - sz
    for i, (a, b) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
        center = (a * (sx / 2 - 0.05), b * (sy / 2 - 0.05), -sz - leg / 2)
        add_box(stage, f"/Table/Leg_{i}", (0.06, 0.06, leg), center, metal)
    stage.GetRootLayer().Save()


def make_bin(path: Path, size: list, wall: float = 0.01) -> None:
    """위가 뚫린 상자. 판 다섯 장으로 만들어 충돌 형상도 속이 빈 모양이 된다."""
    stage = new_stage(path, "/Bin")
    plastic = add_material(stage, "/Bin/Materials/Plastic", (0.12, 0.2, 0.3), 0.5, 0.5)
    sx, sy, sz = size
    add_box(stage, "/Bin/Bottom", (sx, sy, wall), (0, 0, wall / 2), plastic)
    for i, side in enumerate((-1, 1)):
        add_box(stage, f"/Bin/WallX_{i}", (wall, sy, sz), (side * (sx - wall) / 2, 0, sz / 2), plastic)
        add_box(stage, f"/Bin/WallY_{i}", (sx, wall, sz), (0, side * (sy - wall) / 2, sz / 2), plastic)
    stage.GetRootLayer().Save()


def make_cube(path: Path) -> None:
    stage = new_stage(path, "/Cube")
    root = stage.GetDefaultPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(CUBE_MASS)
    paint = add_material(stage, "/Cube/Materials/Paint", (0.5, 0.5, 0.5), 0.5, 0.8)
    add_box(stage, "/Cube/Geom", (CUBE_SIZE,) * 3, (0, 0, 0), paint)
    stage.GetRootLayer().Save()


def place(stage: Usd.Stage, path: str, asset: str, position: tuple) -> Usd.Prim:
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    xform.GetPrim().GetReferences().AddReference(asset)
    return xform.GetPrim()


def make_cell(path: Path, layout: dict) -> None:
    stage = new_stage(path, "/World")
    table = layout["table"]
    place(stage, "/World/Table", "table.usda", (*table["center"], 0.0))
    place(stage, "/World/Bin", "bin.usda", (*layout["bin"]["position"], 0.0))
    for cube in layout["cubes"]:
        cube_path = f"/World/{cube['name']}"
        place(stage, cube_path, "cube.usda", (*cube["position"], CUBE_SIZE / 2))
        shader = UsdShade.Shader.Get(stage, f"{cube_path}/Materials/Paint/Shader")
        shader.GetInput("diffuseColor").Set(Gf.Vec3f(*cube["color"]))
    UsdGeom.Xform.Define(stage, "/World/Robot").GetPrim().GetReferences().AddReference(FRANKA)

    concrete = add_material(stage, "/World/Materials/Concrete", (0.35, 0.35, 0.36), 0.9, 0.8)
    add_box(stage, "/World/Floor", (8.0, 8.0, 0.1), (0, 0, -table["height"] - 0.05), concrete)

    UsdLux.DomeLight.Define(stage, "/World/Lights/Sky").CreateIntensityAttr(350.0)
    lamp = UsdLux.RectLight.Define(stage, "/World/Lights/Lamp")
    lamp.AddTranslateOp().Set(Gf.Vec3d(0.4, 0.0, 2.2))  # RectLight는 아래(-Z)를 비춘다
    lamp.CreateWidthAttr(1.2)
    lamp.CreateHeightAttr(1.2)
    lamp.CreateIntensityAttr(4000.0)

    eye, target = Gf.Vec3d(*layout["camera"]["position"]), Gf.Vec3d(*layout["camera"]["target"])
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
    camera.CreateFocalLengthAttr(24.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", type=Path, default=Path(__file__).with_name("layout.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/workcell"))
    args = parser.parse_args()
    layout = json.loads(args.layout.read_text(encoding="utf8"))
    args.out.mkdir(parents=True, exist_ok=True)
    make_table(args.out / "table.usda", layout["table"])
    make_bin(args.out / "bin.usda", layout["bin"]["size"])
    make_cube(args.out / "cube.usda")
    make_cell(args.out / "workcell.usda", layout)
    for file in sorted(args.out.glob("*.usda")):
        print(f"{file.name}: {file.stat().st_size:,} 바이트")
