"""03-2: 충돌 형상, 마찰, 반발, 물리 간격, 솔버가 결과를 어떻게 바꾸는지 다섯 가지 실험으로 잽니다.

실행 예:
    python physics_props.py              # 다섯 실험 모두
    python physics_props.py --only friction
"""

import argparse
import math
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--only", choices=["shape", "friction", "bounce", "step", "solver"])
args = parser.parse_args()

simulation_app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.stage as stage_utils
import omni.timeline
from isaacsim.core.experimental.materials import RigidBodyMaterial
from isaacsim.core.experimental.objects import Cube, GroundPlane, Mesh, Sphere
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager

GRAVITY = 9.81


def new_scene() -> None:
    omni.timeline.get_timeline_interface().stop()
    simulation_app.update()
    stage_utils.create_new_stage()
    SimulationManager.setup_simulation(dt=1.0 / 60.0, device="cpu")


def start(dt: float) -> None:
    """물리 간격을 정하고 재생한다. 이후 SimulationManager.step으로 물리만 진행시킨다."""
    SimulationManager.set_physics_dt(dt)
    omni.timeline.get_timeline_interface().play()
    simulation_app.update()


def add_body(path: str, mass: float, material: RigidBodyMaterial | None = None) -> RigidPrim:
    body = RigidPrim(path, masses=mass)
    geom = GeomPrim(path, apply_collision_apis=True)
    if material is not None:
        geom.apply_physics_materials(material)
    return body


def reset(body: RigidPrim, xyz: list[float], quaternion: list[float] | None = None) -> None:
    body.set_world_poses(positions=xyz, orientations=quaternion)
    body.set_velocities([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])


def position(body: RigidPrim) -> list[float]:
    return body.get_world_poses()[0].numpy()[0].tolist()


def make_cup(path: str, x: float) -> GeomPrim:
    """벽 네 개와 바닥으로 된 위가 뚫린 상자를 메시 하나로 만든다. 안쪽 0.4 m, 높이 0.4 m."""
    points, faces = [], []
    walls = [((0, 0, 0.02), (0.5, 0.5, 0.04))]
    walls += [((s * 0.225, 0, 0.2), (0.05, 0.5, 0.4)) for s in (-1, 1)]
    walls += [((0, s * 0.225, 0.2), (0.4, 0.05, 0.4)) for s in (-1, 1)]
    for (cx, cy, cz), (sx, sy, sz) in walls:
        base = len(points)
        for dz in (-0.5, 0.5):
            for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                points.append([cx + dx * sx, cy + dy * sy, cz + dz * sz])
        for quad in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            faces += [base + quad[0], base + quad[1], base + quad[2]]
            faces += [base + quad[0], base + quad[2], base + quad[3]]
    mesh = Mesh(path, positions=[x, 0.0, 0.0])
    mesh.set_points([points])
    mesh.set_face_specs([faces], [[3] * (len(faces) // 3)])
    return GeomPrim(path, apply_collision_apis=True)


def experiment_shape() -> None:
    print("\n[1] 컵에 공 떨어뜨리기: 2초 뒤 공 중심의 높이 (컵 높이 0.4 m, 공 반지름 0.1 m)")
    new_scene()
    GroundPlane("/World/Ground", positions=[0.0, 0.0, 0.0])
    cases = [("convexHull", False), ("boundingCube", False), ("convexDecomposition", False), ("none", False)]
    cases += [("convexDecomposition", True), ("none", True)]
    balls = []
    for i, (name, moving) in enumerate(cases):
        make_cup(f"/World/Cup_{i}", 1.5 * i).set_collision_approximations(name)
        if moving:
            RigidPrim(f"/World/Cup_{i}", masses=1.0)
        ball = Sphere(f"/World/Ball_{i}", radii=0.1, positions=[1.5 * i, 0.0, 0.8])
        ball.set_display_colors([0.9, 0.3, 0.05])
        balls.append(add_body(f"/World/Ball_{i}", 0.2))
    Path("outputs").mkdir(exist_ok=True)
    stage_utils.save_stage(str(Path("outputs/cups.usda").resolve()))  # 렌더링이나 GUI로 볼 때 쓴다
    start(1.0 / 60.0)
    SimulationManager.step(steps=120)
    for (name, moving), ball in zip(cases, balls):
        z = position(ball)[2]
        print(f"  {'움직이는 컵' if moving else '고정된 컵'}  {name:20s} {z:6.3f} m  {'컵 안' if z < 0.3 else '컵 위'}")


def experiment_friction(angle_deg: float = 20.0, seconds: float = 1.0) -> None:
    angle = math.radians(angle_deg)
    print(f"\n[2] {angle_deg:.0f}도 경사면: {seconds:.0f}초 동안 미끄러진 거리 (tan {angle_deg:.0f}도 = {math.tan(angle):.3f})")
    new_scene()
    coefficients = [0.1, 0.2, 0.3, 0.4, 0.5]
    tilt = [math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0]  # Y축으로 기울임: +X 쪽이 낮다
    normal = [math.sin(angle), 0.0, math.cos(angle)]
    boxes, starts = [], []
    for i, mu in enumerate(coefficients):
        material = RigidBodyMaterial(f"/World/Mat_{i}", static_frictions=mu, dynamic_frictions=mu, restitutions=0.0)
        y = 1.0 * i
        Cube(f"/World/Ramp_{i}", sizes=1.0, scales=[12.0, 0.8, 0.1], positions=[0.0, y, 5.0], orientations=tilt)
        GeomPrim(f"/World/Ramp_{i}", apply_collision_apis=True).apply_physics_materials(material)
        p = [normal[0] * 0.15, y, 5.0 + normal[2] * 0.15]
        Cube(f"/World/Box_{i}", sizes=0.2, positions=p, orientations=tilt)
        boxes.append(add_body(f"/World/Box_{i}", 1.0, material))
        starts.append(p)
    start(1.0 / 240.0)
    for box, p0 in zip(boxes, starts):  # 준비하는 동안 움직인 만큼 되돌린다
        reset(box, p0, tilt)
    SimulationManager.step(steps=round(seconds * 240))
    print("  마찰계수   측정      이론")
    for mu, box, p0 in zip(coefficients, boxes, starts):
        p = position(box)
        slid = math.dist(p, p0)
        theory = 0.5 * max(0.0, GRAVITY * (math.sin(angle) - mu * math.cos(angle))) * seconds**2
        print(f"  {mu:.1f}      {slid:6.3f} m  {theory:6.3f} m")


def experiment_bounce(height: float = 1.0) -> None:
    print(f"\n[3] 공 튀기기: 바닥에서 {height:.0f} m 띄워 놓았을 때 첫 번째로 튀어 오른 높이")
    new_scene()
    ground = GroundPlane("/World/Ground", positions=[0.0, 0.0, 0.0])
    ground_material = RigidBodyMaterial("/World/GroundMat", static_frictions=0.5, dynamic_frictions=0.5, restitutions=0.0)
    ground.apply_physics_materials(ground_material)
    values = [0.0, 0.3, 0.6, 0.9]
    balls = []
    for i, e in enumerate(values):
        material = RigidBodyMaterial(f"/World/Mat_{i}", static_frictions=0.5, dynamic_frictions=0.5, restitutions=e)
        Sphere(f"/World/Ball_{i}", radii=0.1, positions=[1.0 * i, 0.0, height + 0.1])
        balls.append(add_body(f"/World/Ball_{i}", 0.2, material))
    start(1.0 / 240.0)
    for i, ball in enumerate(balls):
        reset(ball, [1.0 * i, 0.0, height + 0.1])
    tracks = [[] for _ in values]
    for _ in range(480):
        SimulationManager.step()
        for track, ball in zip(tracks, balls):
            track.append(position(ball)[2] - 0.1)
    print("  공의 반발계수  측정     이론(바닥 0과 평균)")
    for e, track in zip(values, tracks):
        first_hit = next(i for i, z in enumerate(track) if z < 0.02)
        peak = 0.0
        for a, b in zip(track[first_hit:], track[first_hit + 1 :]):
            peak = max(peak, b)
            if peak > 0.02 and b < a:
                break
        combined = (e + 0.0) / 2  # 두 재질의 값을 평균한다(기본 방식)
        print(f"  {e:.1f}          {peak:5.3f} m  {combined**2 * height:5.3f} m")


def experiment_step() -> None:
    print("\n[4] 두께 2 cm 벽에 초속 20 m로 던진 지름 4 cm 공: 0.5초 뒤 위치 (벽은 x = 1 m)")
    for ccd in (False, True):
        for hz in (60, 120, 240, 480, 1200):
            new_scene()
            Cube("/World/Wall", sizes=1.0, scales=[0.02, 1.0, 1.0], positions=[1.0, 0.0, 0.5])
            GeomPrim("/World/Wall", apply_collision_apis=True)
            Sphere("/World/Ball", radii=0.02, positions=[0.03, 0.0, 0.5])
            ball = add_body("/World/Ball", 0.05)
            ball.set_enabled_gravities([False])
            if ccd:
                from pxr import PhysxSchema

                SimulationManager.get_physics_scenes()[0].set_enabled_ccd(True)
                prim = stage_utils.get_current_stage().GetPrimAtPath("/World/Ball")
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateEnableCCDAttr(True)
            start(1.0 / hz)
            ball.set_world_poses(positions=[0.03, 0.0, 0.5])
            ball.set_velocities([20.0, 0.0, 0.0], [0.0, 0.0, 0.0])
            SimulationManager.step(steps=hz // 2)
            x = position(ball)[0]
            print(f"  CCD {'켬' if ccd else '끔'}  1/{hz}초 (한 스텝 {2000 / hz:4.1f} cm): x = {x:6.2f} m  {'통과' if x > 1.0 else '막힘'}")


def experiment_solver() -> None:
    print("\n[5] 1 kg 상자 세 개 위에 100 kg 상자 올리기: 5초 뒤 맨 위 상자의 높이 (서 있으면 0.7 m)")
    from pxr import PhysxSchema

    for iterations in (1, 4, 8, 16, 32):
        new_scene()
        GroundPlane("/World/Ground", positions=[0.0, 0.0, 0.0])
        for i, mass in enumerate([1.0, 1.0, 1.0, 100.0]):
            path = f"/World/Box_{i}"
            Cube(path, sizes=0.2, positions=[0.0, 0.0, 0.1 + 0.2 * i])
            top = add_body(path, mass)
            prim = stage_utils.get_current_stage().GetPrimAtPath(path)
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSolverPositionIterationCountAttr(iterations)
        start(1.0 / 60.0)
        SimulationManager.step(steps=300)
        z = position(top)[2]
        print(f"  위치 반복 {iterations:2d}회: {z:.3f} m  {'서 있음' if z > 0.65 else '무너짐'}")


experiments = {
    "shape": experiment_shape,
    "friction": experiment_friction,
    "bounce": experiment_bounce,
    "step": experiment_step,
    "solver": experiment_solver,
}
for name, run in experiments.items():
    if args.only in (None, name):
        run()

simulation_app.close()
