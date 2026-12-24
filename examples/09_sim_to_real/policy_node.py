"""09-5 내보낸 Go2 보행 정책을 실행하는 ROS 2 노드 (Isaac Lab과 PyTorch 불필요).

구독: /joint_states (JointState), /imu (Imu), /odom (Odometry, twist = 몸통 좌표계 선속도), /cmd_vel (Twist)
발행: /joint_command (JointState, position = 목표 관절 각도)

    python3 policy_node.py --onnx policy.onnx --meta obs.json
"""

import argparse
import json
import time

import numpy as np
import onnxruntime as ort
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState

STALE_S = 0.1  # 상태가 이 시간보다 오래 끊기면 기본 자세를 명령


def projected_gravity(q):
    """몸통 자세(쿼터니언 x, y, z, w)에서 몸통 좌표계의 중력 방향을 구합니다."""
    x, y, z, w = q.x, q.y, q.z, q.w
    return [-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))]


def build_observation(joint_msg, names, default, lin_vel, ang_vel, gravity, command, last_action):
    """학습 때와 같은 순서로 관측 48개를 만듭니다."""
    index = [joint_msg.name.index(n) for n in names]
    pos = np.array(joint_msg.position, dtype=np.float32)[index]
    vel = np.array(joint_msg.velocity, dtype=np.float32)[index]
    return np.concatenate([lin_vel, ang_vel, gravity, command, pos - default, vel, last_action]).astype(np.float32)


class PolicyNode(Node):
    def __init__(self, onnx_path, meta):
        super().__init__("go2_policy")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.names = meta["joint_names"]  # 학습할 때의 관절 순서
        self.default = np.array(meta["default_joint_pos"], dtype=np.float32)
        self.scale = meta["action_scale"]
        self.last_action = np.zeros(len(self.names), dtype=np.float32)
        self.command = np.zeros(3, dtype=np.float32)
        self.joint = self.imu = self.odom = None
        self.used = {}  # 이미 사용한 메시지
        self.last_state_time = None
        self.pub = self.create_publisher(JointState, "/joint_command", 10)
        self.create_subscription(JointState, "/joint_states", lambda m: setattr(self, "joint", m), 10)
        self.create_subscription(Imu, "/imu", lambda m: setattr(self, "imu", m), 10)
        self.create_subscription(Odometry, "/odom", lambda m: setattr(self, "odom", m), 10)
        self.create_subscription(Twist, "/cmd_vel", self.on_command, 10)
        self.create_timer(meta["period_s"], self.tick)

    def on_command(self, msg):
        # 학습한 명령 범위(-1~1)를 벗어나지 않게 자른다
        self.command = np.clip([msg.linear.x, msg.linear.y, msg.angular.z], -1.0, 1.0).astype(np.float32)

    def tick(self):
        state = {"joint": self.joint, "imu": self.imu, "odom": self.odom}
        fresh = all(m is not None and m is not self.used.get(k) for k, m in state.items())
        if not fresh:
            if self.last_state_time and time.monotonic() - self.last_state_time > STALE_S:
                self.last_action[:] = 0.0
                self.publish(self.default, self.get_clock().now().to_msg())
            return
        self.used = state
        self.last_state_time = time.monotonic()
        v, w = state["odom"].twist.twist.linear, state["imu"].angular_velocity
        gravity = projected_gravity(state["imu"].orientation)
        # 드라이버의 관절 순서는 학습 때와 다를 수 있으므로 이름으로 맞춘다
        obs = build_observation(
            state["joint"],
            self.names,
            self.default,
            [v.x, v.y, v.z],
            [w.x, w.y, w.z],
            gravity,
            self.command,
            self.last_action,
        )
        self.last_action = self.session.run(None, {self.input_name: obs[None]})[0][0]
        self.publish(self.default + self.scale * self.last_action, state["joint"].header.stamp)

    def publish(self, target, stamp):
        msg = JointState()
        msg.header.stamp = stamp
        msg.name = self.names
        msg.position = [float(x) for x in target]
        self.pub.publish(msg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--meta", required=True, help="eval_robustness.py --dump_obs가 만든 .json")
    args = parser.parse_args()
    with open(args.meta) as f:
        meta = json.load(f)
    rclpy.init()
    node = PolicyNode(args.onnx, meta)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
