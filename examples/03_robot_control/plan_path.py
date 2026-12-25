"""04-3: 기둥을 피해 가는 팔 경로를 cuMotion으로 계획하고, 속도 제한과 실패 사례를 확인합니다.

실행 예:
    python plan_path.py
"""

import argparse
import csv
import math
import time
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true")
args = parser.parse_args()
simulation_app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})

import isaacsim.core.experimental.utils.app as app_utils

app_utils.enable_extension("isaacsim.robot_motion.cumotion")
simulation_app.update()

import numpy as np
import omni.usd
import warp as wp
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.cumotion import (
    CumotionWorldInterface,
    GraphBasedMotionPlanner,
    TrajectoryGenerator,
    load_cumotion_supported_robot,
)
from isaacsim.sensors.experimental.rtx import CameraSensor
from pxr import Gf, UsdGeom, UsdPhysics

from cell import arm_positions, follow_target, load_cell, photograph, reset, start, tip_position
from franka_kinematics import MAX_VELOCITY, READY, forward, inverse, look_down

DT = 1.0 / 120.0
OUT = Path("outputs/plan_path")
OUT.mkdir(parents=True, exist_ok=True)
PILLAR_SIZE, PILLAR_POSITION = (0.06, 0.06, 0.45), (0.45, 0.0, 0.225)
FROM, TO = look_down([0.45, 0.25, 0.15]), look_down([0.45, -0.35, 0.15])

# 큐브와 상자 사이에 기둥을 세운다. 고정하지 않았으므로 팔이 건드리면 쓰러진다
load_cell(simulation_app, DT)
stage = omni.usd.get_context().get_stage()
pillar = UsdGeom.Cube.Define(stage, "/World/Pillar")
pillar.GetSizeAttr().Set(1.0)
pillar.AddTranslateOp().Set(Gf.Vec3d(*PILLAR_POSITION))
pillar.AddOrientOp().Set(Gf.Quatf(1.0))
pillar.AddScaleOp().Set(Gf.Vec3f(*PILLAR_SIZE))
pillar.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.45, 0.05)])
UsdPhysics.CollisionAPI.Apply(pillar.GetPrim())
UsdPhysics.RigidBodyAPI.Apply(pillar.GetPrim())
UsdPhysics.MassAPI.Apply(pillar.GetPrim()).CreateMassAttr(0.5)
camera = CameraSensor("/World/Camera", resolution=(720, 1280), annotators=["rgb"])
robot = start(simulation_app)
pillar_body = RigidPrim("/World/Pillar")

# 계획기에 로봇과 장애물(탁자, 기둥)을 알려 준다
franka = load_cumotion_supported_robot("franka")
world = CumotionWorldInterface()
boxes = {"/World/Table/Top": ((1.2, 1.4, 0.04), (0.35, 0.0, -0.02)), "/World/Pillar": (PILLAR_SIZE, PILLAR_POSITION)}


def array(values):
    return wp.array(np.array(values, dtype=np.float32), dtype=wp.float32, device="cpu")


world.add_cubes(
    prim_paths=list(boxes),
    sizes=array([[1.0]] * 2),
    scales=array([size for size, _ in boxes.values()]),
    safety_tolerances=array([[0.0], [0.02]]),  # 기둥에서는 2 cm 더 떨어져 지나간다
    poses=(array([center for _, center in boxes.values()]), array([[1.0, 0, 0, 0]] * 2)),
    enabled_array=wp.array([[True]] * 2, dtype=wp.bool, device="cpu"),
)
world.world_view.update()
planner = GraphBasedMotionPlanner(cumotion_robot=franka, cumotion_world_interface=world)
print(f"\n계획기가 다루는 관절: {franka.controlled_joint_names}")
print(f"계획기가 아는 도구 좌표계: {franka.robot_description.tool_frame_names()}")

q_from, ok_from, _ = inverse(FROM, READY)
q_to, ok_to, _ = inverse(TO, READY)
print(f"출발, 도착 자세의 역기구학: {ok_from}, {ok_to}")


def follow(target_at, duration: float, shoot: str = "", shoot_at: float = 0.5):
    """target_at(t)가 주는 관절 각도를 따라가며 (손끝 자취, 최고 속도 비율, 추종 오차, 기둥 기울기)를 잰다."""
    reset(robot, q_from)
    pillar_body.set_world_poses(positions=[PILLAR_POSITION], orientations=[[1.0, 0, 0, 0]])
    pillar_body.set_velocities([0.0] * 3, [0.0] * 3)
    SimulationManager.step(steps=30)
    path, speed, error, previous = [], 0.0, 0.0, q_from
    steps = math.ceil(duration / DT)
    for i in range(steps + round(1.0 / DT)):
        target = target_at(min((i + 1) * DT, duration))
        follow_target(robot, target, previous, DT)
        previous = target
        SimulationManager.step()
        path.append(tip_position(robot))
        speed = max(speed, (abs(robot.get_dof_velocities().numpy()[0][:7]) / MAX_VELOCITY).max())
        if i < steps:
            error = max(error, abs(arm_positions(robot) - target).max())
        if shoot and i == int(steps * shoot_at):
            photograph(camera, OUT / f"{shoot}.png")
    w, x, y, z = pillar_body.get_world_poses()[1].numpy()[0]
    tilt = math.degrees(math.acos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
    return np.array(path), speed, math.degrees(error), tilt


def ease(t: float, duration: float) -> float:
    s = min(1.0, t / duration)
    return s * s * (3 - 2 * s)


def report(name: str, result) -> None:
    path, speed, error, tilt = result
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    near = path[np.argmin(abs(path[:, 1]))]
    print(f"  {name}: 손끝이 움직인 거리 {length:.3f} m, 기둥 옆(y = 0)을 지날 때 손끝 ({near[0]:.2f}, {near[1]:.2f}, {near[2]:.2f}), "
          f"최고 속도 {100 * speed:.0f}%, 추종 오차 {error:.2f}도, 기둥 {'쓰러짐' if tilt > 10 else '그대로'} (기울기 {tilt:.0f}도)")
    rows.extend((name, *p) for p in path[::4])


rows = []
print("\n[1] 장애물을 모르는 두 경로 (3초)")


def straight(t: float) -> np.ndarray:
    return q_from + ease(t, 3.0) * (q_to - q_from)


report("관절 공간 직선", follow(straight, 3.0))
follow(straight, 3.0, "joint_line")  # 사진은 따로 한 번 더 움직이며 찍는다
line, q, solved = [], q_from, True
for s in np.linspace(0, 1, 361):
    q, ok, _ = inverse(look_down(FROM[:3, 3] + s * (TO[:3, 3] - FROM[:3, 3])), q)
    solved &= ok
    line.append(q)
line = np.array(line)
print(f"  작업 공간 직선 위 361개 점의 역기구학: {'모두 풀림' if solved else '풀리지 않은 점 있음'}")
report("작업 공간 직선", follow(lambda t: line[round(360 * ease(t, 3.0))], 3.0))

print("\n[2] cuMotion으로 계획한 경로")
elapsed = []
for _ in range(10):
    begin = time.perf_counter()
    plan = planner.plan_to_cspace_target(q_from, q_to)
    elapsed.append(time.perf_counter() - begin)
waypoints = plan.get_waypoints().numpy()
print(f"  계획 시간 {1000 * np.median(elapsed):.0f} ms (10회 중앙값), 경유점 {len(waypoints)}개")
generator = TrajectoryGenerator(franka, robot_joint_space=robot.dof_names)
trajectory = generator.generate_trajectory_from_cspace_waypoints(waypoints)


def sample(trajectory, t: float) -> np.ndarray:
    return trajectory.get_target_state(t).joints.positions.numpy().astype(float).reshape(-1)[:7]


print(f"  부드러운 궤적의 길이 {trajectory.duration:.2f}초")
report("계획한 경로", follow(lambda t: sample(trajectory, t), trajectory.duration))
follow(lambda t: sample(trajectory, t), trajectory.duration, "planned")

print("\n[3] 속도 제한을 낮춘 궤적")
for scale in (1.0, 0.5, 0.25):
    generator.get_cspace_trajectory_generator().set_velocity_limits(MAX_VELOCITY * scale)
    slow = generator.generate_trajectory_from_cspace_waypoints(waypoints)
    report(f"제한 {100 * scale:.0f}% ({slow.duration:.2f}초)", follow(lambda t: sample(slow, t), slow.duration))

print("\n[4] 계획이 실패하는 경우")


def attempt(name: str, function) -> None:
    begin = time.perf_counter()
    try:
        result = function()
        outcome = "계획 없음(None)" if result is None else f"경유점 {result.get_waypoints_count()}개"
    except Exception as e:
        outcome = f"{type(e).__name__}: {str(e).splitlines()[0][:80]}"
    print(f"  {name}: {outcome}, {time.perf_counter() - begin:.2f}초")


DOWN = [0.0, 1.0, 0.0, 0.0]
inside, inside_ok, _ = inverse(look_down([0.45, 0.0, 0.15]), READY)
beyond = READY.copy()
beyond[3] = 0.5
hand = (TO[:3, 3] + [0, 0, 0.1034]).tolist()
hand_planner = GraphBasedMotionPlanner(cumotion_robot=franka, cumotion_world_interface=world, tool_frame="panda_hand")
attempt("상자 위 (비교용)", lambda: hand_planner.plan_to_pose_target(q_from, hand, DOWN))
attempt("팔이 닿지 않는 곳 (x 1.2 m)", lambda: hand_planner.plan_to_pose_target(q_from, [1.2, 0.0, 0.3], DOWN))
attempt("기둥 속", lambda: planner.plan_to_cspace_target(q_from, inside))
attempt("관절 한계 밖", lambda: planner.plan_to_cspace_target(q_from, beyond))
attempt("출발 자세가 기둥에 닿아 있음", lambda: planner.plan_to_cspace_target(inside, q_to))

with open(OUT / "paths.csv", "w", newline="", encoding="utf8") as f:
    csv.writer(f).writerows([("path", "x", "y", "z"), *rows])
print(f"저장 위치: {OUT}")
simulation_app.close()
