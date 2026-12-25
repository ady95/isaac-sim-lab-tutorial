"""04-5: Jetbot의 카메라, 주행 거리, 시계를 ROS 2로 내보내고 /cmd_vel을 받아 움직입니다.

ROS 2 환경 변수를 먼저 설정하고 실행합니다(README 참고).

실행 예:
    python sim_bridge.py --seconds 40
"""

import argparse
import csv
import math
import time
from pathlib import Path

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=40.0)
parser.add_argument("--timeout", type=float, default=0.5, help="명령이 이 시간(초) 동안 끊기면 멈춘다. 0이면 멈추지 않는다")
parser.add_argument("--gui", action="store_true")
args = parser.parse_args()
simulation_app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})

import isaacsim.core.experimental.utils.app as app_utils

app_utils.enable_extension("isaacsim.ros2.bridge")
app_utils.enable_extension("isaacsim.robot.experimental.wheeled_robots")
simulation_app.update()

import omni.graph.core as og
import omni.replicator.core as rep
import omni.usd
import usdrt.Sdf
from isaacsim.robot.experimental.wheeled_robots.controllers import DifferentialController
from pxr import Gf, UsdGeom

from jetbot import DT, WHEEL_BASE, WHEEL_RADIUS, Jetbot, load_world

OUT = Path("outputs/sim_bridge")
OUT.mkdir(parents=True, exist_ok=True)
BALL = (1.8, 0.9, 0.1)

load_world(simulation_app)
stage = omni.usd.get_context().get_stage()
ball = UsdGeom.Sphere.Define(stage, "/World/Ball")
ball.GetRadiusAttr().Set(0.1)
ball.AddTranslateOp().Set(Gf.Vec3d(*BALL))
ball.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.02, 0.02)])
camera_path = next(str(p.GetPath()) for p in stage.Traverse()
                   if p.IsA(UsdGeom.Camera) and str(p.GetPath()).startswith("/World/Jetbot"))
render_product = rep.create.render_product(camera_path, (320, 240))

GRAPH, keys, BRIDGE = "/World/RosGraph", og.Controller.Keys, "isaacsim.ros2.bridge"
og.Controller.edit(
    {"graph_path": GRAPH, "evaluator_name": "execution"},
    {
        keys.CREATE_NODES: [
            ("Tick", "omni.graph.action.OnPlaybackTick"),
            ("Time", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("Clock", f"{BRIDGE}.ROS2PublishClock"),
            ("Odometry", "isaacsim.core.nodes.IsaacComputeOdometry"),
            ("PublishOdom", f"{BRIDGE}.ROS2PublishOdometry"),
            ("Camera", f"{BRIDGE}.ROS2CameraHelper"),
            ("Twist", f"{BRIDGE}.ROS2SubscribeTwist"),
            ("Received", "omni.graph.action.Counter"),
        ],
        keys.SET_VALUES: [
            ("Clock.inputs:topicName", "clock"),
            ("Odometry.inputs:chassisPrim", [usdrt.Sdf.Path("/World/Jetbot")]),
            ("PublishOdom.inputs:topicName", "odom"),
            ("PublishOdom.inputs:odomFrameId", "odom"),
            ("PublishOdom.inputs:chassisFrameId", "base_link"),
            ("Camera.inputs:renderProductPath", render_product.path),
            ("Camera.inputs:topicName", "camera/image_raw"),
            ("Camera.inputs:frameId", "camera"),
            ("Camera.inputs:type", "rgb"),
            ("Twist.inputs:topicName", "cmd_vel"),
        ],
        keys.CONNECT: [
            ("Tick.outputs:tick", "Clock.inputs:execIn"),
            ("Tick.outputs:tick", "Odometry.inputs:execIn"),
            ("Tick.outputs:tick", "Camera.inputs:execIn"),
            ("Tick.outputs:tick", "Twist.inputs:execIn"),
            ("Twist.outputs:execOut", "Received.inputs:execIn"),
            ("Time.outputs:simulationTime", "Clock.inputs:timeStamp"),
            ("Time.outputs:simulationTime", "PublishOdom.inputs:timeStamp"),
            ("Odometry.outputs:execOut", "PublishOdom.inputs:execIn"),
            ("Odometry.outputs:position", "PublishOdom.inputs:position"),
            ("Odometry.outputs:orientation", "PublishOdom.inputs:orientation"),
            ("Odometry.outputs:linearVelocity", "PublishOdom.inputs:linearVelocity"),
            ("Odometry.outputs:angularVelocity", "PublishOdom.inputs:angularVelocity"),
        ],
    },
)


def read(name: str):
    return og.Controller.get(og.Controller.attribute(f"{GRAPH}/{name}"))


jetbot = Jetbot(simulation_app)
controller = DifferentialController(wheel_radius=WHEEL_RADIUS, wheel_base=WHEEL_BASE)
rows, count, last_command, first_command = [], 0, -1e9, None
begin = time.perf_counter()
print("\n준비 완료", flush=True)
for i in range(round(args.seconds / DT)):
    now = i * DT
    received = int(read("Received.outputs:count"))
    if received != count:
        count, last_command = received, now
        first_command = now if first_command is None else first_command
    v = w = 0.0
    if count and (args.timeout == 0 or now - last_command <= args.timeout):
        v, w = float(read("Twist.outputs:linearVelocity")[0]), float(read("Twist.outputs:angularVelocity")[2])
    wheels = controller.forward([v, w])
    jetbot.set_wheels([float(x) for x in (wheels.numpy() if hasattr(wheels, "numpy") else wheels)])
    simulation_app.update()
    rows.append((round(now, 4), *jetbot.pose(), v, w))
    ahead = (i + 1) * DT - (time.perf_counter() - begin)  # 실제 시간보다 앞서지 않게 기다린다
    if ahead > 0:
        time.sleep(ahead)

wall = time.perf_counter() - begin
x, y, _ = rows[-1][1:4]
print(f"시뮬레이션 {args.seconds:.0f}초를 도는 데 실제로 {wall:.1f}초")
if first_command is not None:
    print(f"받은 명령 {count}개, 첫 명령 {first_command:.2f}초, 마지막 명령 {last_command:.2f}초")
print(f"마지막 위치 ({x:.2f}, {y:.2f}), 공의 중심까지 {math.dist((x, y), BALL[:2]):.2f} m")
with open(OUT / f"track_timeout{args.timeout:g}.csv", "w", newline="") as f:
    csv.writer(f).writerows([("time_s", "x", "y", "yaw", "v", "w"), *rows])
simulation_app.close()
