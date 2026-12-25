"""4장 공통: 03-6에서 만든 작업 셀을 열고 로봇을 준비 자세로 둡니다. SimulationApp을 만든 뒤에 불러와야 합니다."""

from pathlib import Path

import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.timeline
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager

from franka_kinematics import READY

CELL = Path("outputs/workcell/workcell.usda")
OPEN, CLOSED = 0.04, 0.0  # 손가락 하나가 가운데에서 벌어진 거리(m)
ARM = list(range(7))
FINGERS = [7, 8]
ARMATURE = 0.1  # 팔 관절에 더해 주는 모터 회전자의 관성(kg·m²). 고른 값이며 실물에서 잰 값이 아니다


def load_cell(app, dt: float, cell: Path = CELL) -> None:
    """작업 셀을 연다. 이 뒤에 물체를 더 놓을 수 있고, start()를 부르면 재생이 시작된다."""
    if not cell.exists():
        raise SystemExit(f"{cell}이 없습니다. 03-6의 build_workcell.py를 먼저 실행하세요")
    stage_utils.open_stage(str(cell.resolve()))
    while stage_utils.is_stage_loading():
        app.update()
    SimulationManager.setup_simulation(dt=dt, device="cpu")


def start(app, armature: float = ARMATURE) -> Articulation:
    """재생을 시작하고 로봇을 준비 자세로 둔다. armature가 0이면 관절 2가 0도에 가까울 때 관절 1이 밀려난다(04-4)."""
    robot = Articulation("/World/Robot")
    omni.timeline.get_timeline_interface().play()
    app.update()
    robot.set_dof_armatures([armature] * 7, dof_indices=ARM)
    reset(robot)
    return robot


def reset(robot: Articulation, q=READY) -> None:
    """로봇을 관절 각도 q에 멈춘 채로 옮기고 손을 편다."""
    pose = [*q, OPEN, OPEN]
    robot.set_dof_positions(pose)
    robot.set_dof_velocities([0.0] * 9)
    robot.set_dof_position_targets(pose)
    robot.set_dof_velocity_targets([0.0] * 9)
    robot.set_dof_efforts([0.0] * 9)


def follow_target(robot: Articulation, q, previous, dt: float) -> None:
    """팔의 위치 목표와 함께, 직전 목표와의 차이로 구한 속도 목표도 준다."""
    robot.set_dof_position_targets(q, dof_indices=ARM)
    robot.set_dof_velocity_targets((np.asarray(q) - previous) / dt, dof_indices=ARM)


def photograph(camera, path: Path) -> None:
    """물리를 멈춘 채 화면만 여러 번 그려 사진을 남긴다. app.update()로 그리면 그동안 물리도 흘러간다."""
    from PIL import Image

    for _ in range(30):
        RenderingManager.render()
    data, _ = camera.get_data("rgb")
    Image.fromarray(data.numpy()[..., :3]).save(path)


def arm_positions(robot: Articulation) -> np.ndarray:
    return robot.get_dof_positions().numpy()[0][:7].astype(float)


def tip_position(robot: Articulation) -> np.ndarray:
    """두 손가락 끝의 가운데 위치. 시뮬레이터가 계산한 손(panda_hand)의 자세에서 구한다."""
    position, quat = hand_pose(robot)
    w, x, y, z = quat
    return position + 0.1034 * np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def hand_pose(robot: Articulation):
    from isaacsim.core.experimental.prims import RigidPrim

    if not hasattr(hand_pose, "prim"):
        hand_pose.prim = RigidPrim([p for p in robot.link_paths[0] if p.endswith("panda_hand")])
    positions, quats = hand_pose.prim.get_world_poses()
    return positions.numpy()[0].astype(float), quats.numpy()[0].astype(float)
