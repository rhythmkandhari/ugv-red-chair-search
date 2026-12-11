"""ROS 2 node: camera + LiDAR + odometry in, velocity commands and /mission_status out.

    ros2 run ugv_search mission_node

Uses no ground truth. Needs the simulator (or a robot) publishing camera/image_raw, scan and odom.
"""
import math
import os
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String

from .mission import Mission, camera_pose
from .perception import Perception

DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'chair_yolo11n.pt')


def stamp_of(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


class MissionNode(Node):
    def __init__(self):
        super().__init__('mission_node')
        self.declare_parameter('weights', os.path.normpath(DEFAULT_WEIGHTS))
        weights = self.get_parameter('weights').value
        self.perception = Perception(weights)
        self.perception.process(np.zeros((480, 640, 3), np.uint8))  # warm up
        self.mission = Mission()
        self.poses, self.scan, self.image = deque(maxlen=200), None, None
        self.used_scan = self.used_image = None
        self.status = 'RUNNING'
        self.create_subscription(Odometry, 'odom', self.on_odom, 50)
        self.create_subscription(LaserScan, 'scan', lambda m: setattr(self, 'scan', m), qos_profile_sensor_data)
        self.create_subscription(Image, 'camera/image_raw', lambda m: setattr(self, 'image', m),
                                 qos_profile_sensor_data)
        self.cmd = self.create_publisher(Twist, 'cmd_vel', 10)
        self.report = self.create_publisher(String, 'mission_status', 10)
        self.create_timer(0.1, self.step)
        self.get_logger().info(f'mission node ready, weights {weights}')

    def on_odom(self, m):
        p = m.pose.pose
        self.poses.append((stamp_of(m.header), (p.position.x, p.position.y,
                                                2 * math.atan2(p.orientation.z, p.orientation.w))))

    def pose_at(self, stamp):
        return min(self.poses, key=lambda p: abs(p[0] - stamp))[1]

    def step(self):
        if not (self.poses and self.scan and self.image):
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.status != 'RUNNING':
            self.cmd.publish(Twist())
            self.report.publish(String(data=self.status))
            return
        msg = self.scan
        scan = ([msg.angle_min + i * msg.angle_increment for i in range(len(msg.ranges))],
                msg.ranges, msg.range_max)
        if msg is not self.used_scan:
            self.mission.nav.grid.update(self.pose_at(stamp_of(msg.header)), *scan)
            self.used_scan = msg
        detections = camera = None
        if self.image is not self.used_image:
            image = self.used_image = self.image
            camera = camera_pose(self.pose_at(stamp_of(image.header)))
            frame = np.frombuffer(image.data, np.uint8).reshape(image.height, image.width, 3)[:, :, ::-1]
            detections = self.perception.process(np.ascontiguousarray(frame))
        v, w, self.status = self.mission.step(now, self.poses[-1][1], scan, detections, camera)
        out = Twist()
        out.linear.x, out.angular.z = float(v), float(w)
        self.cmd.publish(out)
        self.report.publish(String(data=f'{self.status} {self.mission.state}'))
        if self.status != 'RUNNING':
            self.get_logger().info(f'{self.status}: {self.mission.log[-1] if self.mission.log else ""}')


def main():
    rclpy.init()
    node = MissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.cmd.publish(Twist())
    node.destroy_node()


if __name__ == '__main__':
    main()
