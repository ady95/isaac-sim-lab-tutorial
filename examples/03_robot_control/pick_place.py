"""04-4: 상태 머신으로 큐브 세 개를 상자에 옮기고 성공률과 수행시간을 잽니다.

실행 예:
    python pick_place.py                          # 20회(큐브 60개)
    python pick_place.py --noise_mm 10            # 큐브 위치를 10 mm쯤 잘못 안다면
    python pick_place.py --speed 2.0              # 두 배 빠르게
    python pick_place.py --armature 0 --posture 0 # 두 가지 개선을 빼면
    python pick_place.py --episodes 1 --gui       # 창을 띄워 한 번만
"""

import argparse
import csv
import math
import time
from collections import Counter
from enum import Enum, auto
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=20)
parser.add_argument("--noise_mm", type=float, default=0.0, help="큐브의 x, y 위치를 잘못 아는 정도(표준편차)")
parser.add_argument("--speed", type=float, default=1.0, help="움직이는 속도의 배율")
parser.add_argument("--armature", type=float, default=0.1, help="팔 관절의 회전자 관성(kg·m²)")
parser.add_argument("--posture", type=float, default=0.02, help="역기구학이 준비 자세를 선호하는 세기")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--photos", action="store_true", help="첫 큐브를 옮기는 동안 단계마다 사진을 남긴다")
parser.add_argument("--gui", action="store_true")
args = parser.parse_args()
simulation_app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})

import numpy as np
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager

from cell import CLOSED, FINGERS, OPEN, follow_target, load_cell, photograph, reset, start
from franka_kinematics import READY, forward, inverse, look_down

DT = 1.0 / 120.0
OUT = Path("outputs/pick_place")
OUT.mkdir(parents=True, exist_ok=True)
BIN_CENTER, BIN_SIZE = np.array([0.45, -0.35]), np.array([0.3, 0.24])
SLOTS = [(-0.08, 0.0), (0.0, 0.0), (0.08, 0.0)]  # 상자 안에서 큐브를 놓을 자리
HOVER = 0.15  # 큐브 위에서 멈추는 높이(m)


class State(Enum):
    APPROACH = auto()  # 큐브 위로
    DESCEND = auto()  # 큐브까지 내려가기
    GRASP = auto()  # 손가락 닫기
    LIFT = auto()  # 들어 올리기
    MOVE = auto()  # 상자 위로
    LOWER = auto()  # 상자 안으로
    RELEASE = auto()  # 손가락 펴기
    RETREAT = auto()  # 위로 빠지기
    DONE = auto()


SECONDS = {State.APPROACH: 1.2, State.DESCEND: 0.8, State.GRASP: 0.4, State.LIFT: 0.6,
           State.MOVE: 1.4, State.LOWER: 0.6, State.RELEASE: 0.3, State.RETREAT: 0.5}


class PickPlace:
    """큐브 하나를 옮기는 상태 머신. step()을 물리 스텝마다 한 번씩 부른다."""

    def __init__(self, cube_xyz, cube_yaw: float, place_xy, start_q):
        # 큐브는 90도마다 같은 모양이므로 손을 가장 적게 돌리는 각도를 고른다
        yaw = (cube_yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        x, y, z = cube_xyz
        above, place = look_down([x, y, HOVER], yaw), [*place_xy, 0.04]
        self.goals = {
            State.APPROACH: above,
            State.DESCEND: look_down([x, y, z], yaw),
            State.LIFT: above,
            State.MOVE: look_down([*place_xy, HOVER]),
            State.LOWER: look_down(place),
            State.RETREAT: look_down([*place_xy, HOVER]),
        }
        self.q, self.finger, self.reason = np.array(start_q), OPEN, ""
        self.enter(State.APPROACH)

    def enter(self, state: State) -> None:
        self.state, self.elapsed = state, 0.0
        self.start_pose = forward(self.q)
        if state in self.goals:
            self.q_start = self.q
            self.q_goal, ok, _ = inverse(self.goals[state], self.q, posture=args.posture)
            if not ok:
                self.state, self.reason = State.DONE, f"{state.name}: 역기구학 실패"

    def step(self, width: float):
        """관절 목표와 손가락 목표를 돌려준다. width는 지금 두 손가락 사이의 거리(m)."""
        if self.state is State.DONE:
            return self.q, self.finger
        duration = SECONDS[self.state] / (args.speed if self.state in self.goals else 1.0)
        self.elapsed += DT
        s = min(1.0, self.elapsed / duration)
        s = s * s * (3 - 2 * s)
        if self.state in (State.APPROACH, State.MOVE):  # 넓은 곳에서는 관절 공간으로
            self.q = self.q_start + s * (self.q_goal - self.q_start)
        elif self.state in self.goals:  # 물체 근처에서는 손끝이 똑바로 오르내리도록
            goal = self.goals[self.state].copy()
            goal[:3, 3] = self.start_pose[:3, 3] + s * (goal[:3, 3] - self.start_pose[:3, 3])
            self.q, _, _ = inverse(goal, self.q, posture=args.posture)
        elif self.state is State.GRASP:
            self.finger = CLOSED
        elif self.state is State.RELEASE:
            self.finger = OPEN
        if self.elapsed >= duration - 1e-9:
            if self.state in (State.GRASP, State.LIFT, State.MOVE) and width < 0.04:
                self.state, self.reason = State.DONE, f"{self.state.name}: 큐브를 쥐지 못함"
            else:
                self.enter(State(self.state.value + 1))
        return self.q, self.finger


def random_layout(rng) -> np.ndarray:
    """큐브 세 개의 (x, y, yaw). 서로 0.1 m 넘게 떨어뜨린다."""
    while True:
        layout = np.column_stack([rng.uniform(0.35, 0.6, 3), rng.uniform(-0.1, 0.3, 3), rng.uniform(-math.pi, math.pi, 3)])
        if min(math.dist(layout[i, :2], layout[j, :2]) for i, j in ((0, 1), (0, 2), (1, 2))) > 0.1:
            return layout


def yaw_of(quat) -> float:
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def in_bin(position) -> bool:
    return bool((abs(position[:2] - BIN_CENTER) < BIN_SIZE / 2).all() and -0.01 < position[2] < 0.08)


load_cell(simulation_app, DT)
if args.photos:
    from isaacsim.sensors.experimental.rtx import CameraSensor

    camera = CameraSensor("/World/Camera", resolution=(720, 1280), annotators=["rgb"])
robot = start(simulation_app, args.armature)
cubes = RigidPrim("/World/Cube_.*")


layout_rng, noise_rng = np.random.default_rng(args.seed), np.random.default_rng(args.seed + 1000)
rows, reasons = [], Counter()
begin = time.perf_counter()
for episode in range(args.episodes):
    layout = random_layout(layout_rng)
    reset(robot)
    half = layout[:, 2] / 2
    zeros = np.zeros(3)
    cubes.set_world_poses(positions=np.column_stack([layout[:, :2], np.full(3, 0.025)]),
                          orientations=np.column_stack([np.cos(half), zeros, zeros, np.sin(half)]))
    cubes.set_velocities(np.zeros((3, 3)), np.zeros((3, 3)))
    SimulationManager.step(steps=30)
    q, times, notes = READY, [], []
    for i, slot in enumerate(SLOTS):
        positions, quats = (a.numpy().astype(float) for a in cubes.get_world_poses())
        seen = positions[i].copy()
        seen[:2] += noise_rng.normal(0.0, 1.0, 2) * args.noise_mm / 1000
        task = PickPlace(seen, yaw_of(quats[i]), BIN_CENTER + slot, q)
        steps = 0
        while task.state is not State.DONE:
            before = task.state
            width = float(robot.get_dof_positions().numpy()[0][FINGERS].sum())
            previous = q
            q, finger = task.step(width)
            follow_target(robot, q, previous, DT)
            robot.set_dof_position_targets([finger, finger], dof_indices=FINGERS)
            SimulationManager.step()
            steps += 1
            if args.photos and episode == 0 and i == 0 and task.state is not before:
                photograph(camera, OUT / f"{before.value}_{before.name.lower()}.png")
            if args.gui and steps % 2 == 0:
                RenderingManager.render()  # 물리는 그대로 두고 화면만 그린다
        times.append(steps * DT)
        notes.append(task.reason)
        if task.reason:  # 실패하면 준비 자세로 돌아가 다음 큐브로 넘어간다
            q = READY
            robot.set_dof_position_targets([*q, OPEN, OPEN])
            robot.set_dof_velocity_targets([0.0] * 9)
            SimulationManager.step(steps=120)
    SimulationManager.step(steps=60)
    final = cubes.get_world_poses()[0].numpy()
    for i in range(3):
        ok = in_bin(final[i])
        if not ok:
            reasons[notes[i] or "놓은 뒤 상자 밖"] += 1
        rows.append((episode, i, *layout[i].round(4), ok, round(times[i], 3), notes[i]))

wall = time.perf_counter() - begin
success = np.array([r[5] for r in rows])
cycle = np.array([r[6] for r in rows])[success]
n, p = len(success), success.mean()
margin = 1.96 / (1 + 1.96**2 / n) * math.sqrt(p * (1 - p) / n + 1.96**2 / (4 * n * n))
middle = (p + 1.96**2 / (2 * n)) / (1 + 1.96**2 / n)
print(f"\n조건: {args.episodes}회, 위치 잡음 {args.noise_mm:g} mm, 속도 {args.speed:g}배, 회전자 관성 {args.armature:g}, 자세 선호 {args.posture:g}, 시드 {args.seed}")
print(f"  큐브 성공률 {success.sum()}/{n} = {p:.3f} (95% 신뢰구간 {middle - margin:.3f}~{middle + margin:.3f})")
print(f"  세 개를 모두 옮긴 비율 {success.reshape(-1, 3).all(axis=1).mean():.3f}")
if len(cycle):
    print(f"  큐브 하나당 수행시간 {cycle.mean():.2f}초 (시뮬레이션 시간), 실제 실행에 걸린 시간 {wall:.0f}초")
for reason, count in reasons.most_common():
    print(f"  실패 {count}건: {reason}")
name = f"noise{args.noise_mm:g}_speed{args.speed:g}_armature{args.armature:g}_posture{args.posture:g}_seed{args.seed}.csv"
with open(OUT / name, "w", newline="", encoding="utf8") as f:
    csv.writer(f).writerows([("episode", "cube", "x", "y", "yaw", "success", "seconds", "note"), *rows])
print(f"저장 위치: {OUT / name}")
simulation_app.close()
