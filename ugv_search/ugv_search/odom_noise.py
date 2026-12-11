"""Corrupts wheel-encoder odometry with a scale error and a heading drift.

/wheel_odom (from the Gazebo diff-drive plugin) -> /odom + odom->base_footprint TF.
Assumption: scale error is constant per trial, 2-3 %, sign picked by the seed;
heading drifts at a constant 0.1 deg/s, sign picked by the seed.
"""
import math
import random

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


def sample_errors(seed, multiplier=1.0):
    """Return (scale_error, drift_rad_per_s) for one trial."""
    rng = random.Random(seed)
    scale = rng.choice((-1, 1)) * rng.uniform(0.02, 0.03)
    drift = rng.choice((-1, 1)) * math.radians(0.1)
    return scale * multiplier, drift * multiplier


def noisy_step(noisy, prev, cur, dt, scale, drift):
    """Apply the motion prev->cur (true encoder poses) to the noisy pose, with errors.

    Poses are (x, y, yaw).
    """
    dx, dy = cur[0] - prev[0], cur[1] - prev[1]
    ds = (dx * math.cos(prev[2]) + dy * math.sin(prev[2])) * (1 + scale)
    turn = math.remainder(cur[2] - prev[2], math.tau)
    turn = turn * (1 + scale) + drift * dt
    mid = noisy[2] + turn / 2
    return (noisy[0] + ds * math.cos(mid),
            noisy[1] + ds * math.sin(mid),
            math.remainder(noisy[2] + turn, math.tau))


class OdomNoise(Node):
    def __init__(self):
        super().__init__('odom_noise')
        seed = self.declare_parameter('seed', 0).value
        multiplier = self.declare_parameter('multiplier', 1.0).value
        self.scale, self.drift = sample_errors(seed, multiplier)
        self.prev = None
        self.prev_t = 0.0
        self.pose = (0.0, 0.0, 0.0)
        self.pub = self.create_publisher(Odometry, 'odom', 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, 'wheel_odom', self.on_odom, 10)
        self.get_logger().info(
            f'scale error {self.scale:+.4f}, drift {math.degrees(self.drift):+.3f} deg/s')

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        cur = (p.x, p.y, 2 * math.atan2(q.z, q.w))
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.prev is not None:
            self.pose = noisy_step(self.pose, self.prev, cur, t - self.prev_t,
                                   self.scale, self.drift)
        self.prev, self.prev_t = cur, t

        x, y, yaw = self.pose
        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = 'odom'
        out.child_frame_id = 'base_footprint'
        out.pose.pose.position.x = x
        out.pose.pose.position.y = y
        out.pose.pose.orientation.z = math.sin(yaw / 2)
        out.pose.pose.orientation.w = math.cos(yaw / 2)
        out.twist = msg.twist
        out.twist.twist.linear.x *= 1 + self.scale
        out.twist.twist.angular.z = out.twist.twist.angular.z * (1 + self.scale) + self.drift
        self.pub.publish(out)

        tf = TransformStamped()
        tf.header = out.header
        tf.child_frame_id = out.child_frame_id
        tf.transform.translation.x = x
        tf.transform.translation.y = y
        tf.transform.rotation = out.pose.pose.orientation
        self.tf.sendTransform(tf)


def main():
    rclpy.init()
    rclpy.spin(OdomNoise())
