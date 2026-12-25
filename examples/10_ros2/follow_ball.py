"""04-5: ROS 2 노드. 카메라 영상에서 빨간 공을 찾아 그쪽으로 가라는 /cmd_vel을 보냅니다. ROS 2 쪽 터미널에서 실행합니다.

실행 예:
    source /opt/ros/jazzy/setup.bash
    python3 follow_ball.py --stop_after 12
"""

import argparse
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image

NEAR = 0.05  # 공이 화면의 5%를 넘으면 다 온 것으로 본다


class FollowBall(Node):
    def __init__(self):
        super().__init__("follow_ball")
        self.publisher = self.create_publisher(Twist, "cmd_vel", 10)
        self.create_subscription(Image, "camera/image_raw", self.on_image, 10)
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.position, self.images, self.odoms, self.arrived = None, 0, 0, False

    def on_odom(self, message: Odometry) -> None:
        self.position = message.pose.pose.position
        self.odoms += 1

    def on_image(self, message: Image) -> None:
        self.images += 1
        channels = len(message.data) // (message.height * message.width)
        image = np.frombuffer(message.data, np.uint8).reshape(message.height, message.width, channels).astype(int)
        red = (image[..., 0] > 80) & (image[..., 0] > 2 * image[..., 1]) & (image[..., 0] > 2 * image[..., 2])
        area = red.mean()
        command = Twist()
        if area < 0.0002:  # 공이 안 보이면 제자리에서 돌며 찾는다
            command.angular.z = 0.6
        elif area < NEAR:
            offset = np.nonzero(red)[1].mean() / message.width - 0.5  # 왼쪽 끝 -0.5, 오른쪽 끝 0.5
            command.linear.x = 0.2
            command.angular.z = -2.0 * float(offset)
        elif not self.arrived:
            self.arrived = True
            self.get_logger().info(f"도착: 공이 화면의 {100 * area:.1f}%, 위치 ({self.position.x:.2f}, {self.position.y:.2f})")
        self.publisher.publish(command)


parser = argparse.ArgumentParser()
parser.add_argument("--stop_after", type=float, default=30.0, help="첫 영상을 받고 이 시간(초)이 지나면 노드를 끝낸다")
args = parser.parse_args()
rclpy.init()
node = FollowBall()
while node.images == 0:
    rclpy.spin_once(node, timeout_sec=1.0)
begin = time.monotonic()
images, odoms = node.images, node.odoms
while time.monotonic() - begin < args.stop_after:
    rclpy.spin_once(node, timeout_sec=0.1)
elapsed = time.monotonic() - begin
node.get_logger().info(f"받은 영상 {(node.images - images) / elapsed:.1f} Hz, 주행 거리 {(node.odoms - odoms) / elapsed:.1f} Hz")
node.destroy_node()
rclpy.shutdown()
