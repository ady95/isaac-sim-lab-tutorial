"""09-5 시뮬레이션에서 기록한 상태를 ROS 2 토픽으로 흘려 정책 노드의 출력을 대조하는 가짜 로봇.

관측을 센서 메시지로 되돌려 발행하고, 노드가 낸 목표 각도를 시뮬레이션에서 실제로 나온 행동과 비교합니다.
관절 순서는 일부러 뒤집어 보냅니다 (드라이버의 순서가 학습 때와 다른 상황).

    python3 replay_check.py --obs obs.npy --meta obs.json
"""

import argparse
import json
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, JointState

parser = argparse.ArgumentParser()
parser.add_argument("--obs", required=True)
parser.add_argument("--meta", required=True)
args = parser.parse_args()
obs = np.load(args.obs)[:, 0].astype(float)  # 환경 0의 연속된 기록
with open(args.meta) as f:
    meta = json.load(f)
default, names = np.array(meta["default_joint_pos"]), meta["joint_names"]

rclpy.init()
node = rclpy.create_node("replay_check")
pubs = {
    "cmd": node.create_publisher(Twist, "/cmd_vel", 10),
    "imu": node.create_publisher(Imu, "/imu", 10),
    "odom": node.create_publisher(Odometry, "/odom", 10),
    "joint": node.create_publisher(JointState, "/joint_states", 10),
}
received = {}
node.create_subscription(
    JointState,
    "/joint_command",
    lambda m: received.setdefault(m.header.stamp.sec, (time.perf_counter(), dict(zip(m.name, m.position)))),
    10,
)
while pubs["joint"].get_subscription_count() == 0 or node.count_publishers("/joint_command") == 0:
    rclpy.spin_once(node, timeout_sec=0.1)
time.sleep(1.0)


def quaternion_from_gravity(g):
    """중력 방향과 맞는 roll, pitch 자세 (yaw는 관측에 없으므로 0)."""
    g = g / np.linalg.norm(g)
    roll, pitch = np.arctan2(-g[1], -g[2]), np.arcsin(np.clip(g[0], -1, 1))
    cr, sr, cp, sp = np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    return sr * cp, cr * sp, -sr * sp, cr * cp


errors, delays = [], []
for k in range(len(obs) - 1):
    o = obs[k]
    cmd, imu, odom, joint = Twist(), Imu(), Odometry(), JointState()
    cmd.linear.x, cmd.linear.y, cmd.angular.z = o[9:12]
    odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z = o[0:3]
    imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = o[3:6]
    q = imu.orientation
    q.x, q.y, q.z, q.w = quaternion_from_gravity(o[6:9])
    joint.name = names[::-1]
    joint.position, joint.velocity = (o[12:24] + default)[::-1].tolist(), o[24:36][::-1].tolist()
    joint.header.stamp.sec = k + 1  # 요청과 응답을 짝짓는 번호로 사용
    pubs["cmd"].publish(cmd)
    if k == 0:
        time.sleep(0.2)
    sent = time.perf_counter()
    for key, msg in (("imu", imu), ("odom", odom), ("joint", joint)):
        pubs[key].publish(msg)
    while k + 1 not in received:
        rclpy.spin_once(node, timeout_sec=0.05)
        if time.perf_counter() - sent > 2:
            raise SystemExit(f"[대조] {k}번째 상태에 응답이 없습니다")
    arrived, target = received[k + 1]
    # 다음 관측의 '직전 행동' 칸이 시뮬레이션에서 정책이 실제로 낸 행동
    expected = default + meta["action_scale"] * obs[k + 1][36:48]
    errors.append(max(abs(target[n] - e) for n, e in zip(names, expected)))
    delays.append((arrived - sent) * 1000)
print(f"[대조] {len(errors)}스텝, 목표 각도 차이 최대 {max(errors):.2e} rad")
print(f"[대조] 상태 발행 → 명령 수신: 중앙값 {np.median(delays):.1f}ms, 최대 {max(delays):.1f}ms")
