"""03-1: 탁자 파일 하나를 만들어 세 번 재사용하는 장면을 조립합니다. 앱을 켜지 않으므로 GPU가 필요 없습니다.

실행 예:
    python usd_scene.py
"""

from pathlib import Path

from pxr import Gf, Usd, UsdGeom

OUT = Path("outputs/usd_scene")


def new_stage(path: Path, root: str) -> Usd.Stage:
    """미터 단위, Z축이 위인 새 파일을 만든다."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    return stage


def add_box(stage: Usd.Stage, path: str, size: tuple, center: tuple, color: tuple) -> None:
    """한 변이 1인 상자를 만들어 원하는 크기로 늘린다."""
    box = UsdGeom.Cube.Define(stage, path)
    box.GetSizeAttr().Set(1.0)
    box.AddTranslateOp().Set(Gf.Vec3d(*center))
    box.AddScaleOp().Set(Gf.Vec3f(*size))
    box.GetDisplayColorAttr().Set([Gf.Vec3f(*color)])


def make_table(path: Path) -> None:
    stage = new_stage(path, "/Table")
    add_box(stage, "/Table/Top", (1.0, 0.6, 0.04), (0.0, 0.0, 0.73), (0.55, 0.35, 0.18))
    for i, (x, y) in enumerate([(-0.45, -0.25), (0.45, -0.25), (-0.45, 0.25), (0.45, 0.25)]):
        add_box(stage, f"/Table/Leg_{i}", (0.05, 0.05, 0.71), (x, y, 0.355), (0.3, 0.3, 0.3))
    stage.GetRootLayer().Save()


def make_room(path: Path) -> None:
    stage = new_stage(path, "/World")
    for i in range(3):
        table = UsdGeom.Xform.Define(stage, f"/World/Table_{i}")
        table.AddTranslateOp().Set(Gf.Vec3d(1.5 * i, 0.0, 0.0))
        table.GetPrim().GetReferences().AddReference("table.usda")
    # 가운데 탁자의 상판만 파란색으로 덮어쓴다. table.usda는 바뀌지 않는다
    top = UsdGeom.Gprim.Get(stage, "/World/Table_1/Top")
    top.GetDisplayColorAttr().Set([Gf.Vec3f(0.1, 0.3, 0.8)])
    stage.GetRootLayer().Save()


def height_of(stage: Usd.Stage, path: str) -> float:
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    return cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange().GetMax()[2]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("table.usda", "room.usda"):
        (OUT / name).unlink(missing_ok=True)
    make_table(OUT / "table.usda")
    make_room(OUT / "room.usda")

    room = Usd.Stage.Open(str(OUT / "room.usda"))
    print("장면의 Prim:")
    for prim in room.Traverse():
        print(f"  {prim.GetPath()}  ({prim.GetTypeName()})")
    for i in range(3):
        color = UsdGeom.Gprim.Get(room, f"/World/Table_{i}/Top").GetDisplayColorAttr().Get()[0]
        print(f"Table_{i} 상판 색: {tuple(round(c, 2) for c in color)}")
    print(f"탁자 높이: {height_of(room, '/World/Table_0'):.2f} m")
    for name in ("table.usda", "room.usda"):
        print(f"{name}: {(OUT / name).stat().st_size:,} 바이트")
