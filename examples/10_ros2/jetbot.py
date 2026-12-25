"""04-5 공통: 바닥과 Jetbot이 있는 장면. SimulationApp을 만든 뒤에 불러와야 합니다."""

import math

import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.timeline
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

ASSETS = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2"
JETBOT = f"{ASSETS}/Isaac/Robots/NVIDIA/Jetbot/jetbot.usd"
WHEEL_RADIUS, WHEEL_BASE = 0.0335, 0.1204  # 바퀴의 충돌 형상(구)에서 잰 반지름과 두 바퀴 사이 거리(m)
MAX_WHEEL_SPEED = 12.5  # 바퀴 관절에 걸린 최고 속도 719.6도/s(12.56 rad/s)보다 조금 낮게 잡은 값
DT = 1.0 / 60.0


def load_world(app) -> None:
    stage_utils.create_new_stage()
    stage = stage_utils.get_current_stage()
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    ground.GetSizeAttr().Set(1.0)
    ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    ground.AddScaleOp().Set(Gf.Vec3f(12.0, 12.0, 0.1))
    ground.CreateDisplayColorAttr([Gf.Vec3f(0.45, 0.45, 0.47)])
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(1000.0)
    stage_utils.add_reference_to_stage(JETBOT, "/World/Jetbot")
    while stage_utils.is_stage_loading():
        app.update()
    SimulationManager.setup_simulation(dt=DT, device="cpu")


def step(steps: int = 1) -> None:
    SimulationManager.step(steps=steps)


class Jetbot:
    def __init__(self, app):
        self.robot = Articulation("/World/Jetbot")
        omni.timeline.get_timeline_interface().play()
        app.update()
        self.wheels = [self.robot.dof_names.index(n) for n in ("left_wheel_joint", "right_wheel_joint")]
        self.chassis = RigidPrim(self.robot.link_paths[0][0])

    def reset(self) -> None:
        self.robot.set_world_poses(positions=[0.0, 0.0, 0.035], orientations=[1.0, 0.0, 0.0, 0.0])
        self.robot.set_velocities([0.0] * 3, [0.0] * 3)
        self.robot.set_dof_velocities(np.zeros(self.robot.num_dofs))
        self.set_wheels([0.0, 0.0])

    def set_wheels(self, speeds) -> None:
        self.robot.set_dof_velocity_targets(list(speeds), dof_indices=self.wheels)

    def pose(self) -> tuple[float, float, float]:
        """차체의 x, y(m)와 방향(rad)."""
        positions, quats = self.chassis.get_world_poses()
        (x, y, _), (qw, qx, qy, qz) = positions.numpy()[0].tolist(), quats.numpy()[0].tolist()
        return x, y, math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
