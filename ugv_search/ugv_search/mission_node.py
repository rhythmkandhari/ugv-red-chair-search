"""ROS 2 node: camera + LiDAR + odometry in, velocity commands and /mission_status out.

    ros2 run ugv_search mission_node

Uses no ground truth. Needs the simulator (or a robot) publishing camera/image_raw, scan and odom.
"""
import math
import os
from collections import deque

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

from . import grid as G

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
        self.picture = self.create_publisher(Image, 'perception/image', 1)
        self.markers = self.create_publisher(MarkerArray, 'mission/markers', 1)
        self.map = self.create_publisher(OccupancyGrid, 'map', 1)
        self.walls = self.create_publisher(MarkerArray, 'mission/map_markers', 1)
        self.create_timer(1.0, self.publish_map)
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
            frame = np.ascontiguousarray(frame)
            detections = self.perception.process(frame)
            self.draw(frame, detections, image.header)
        v, w, self.status = self.mission.step(now, self.poses[-1][1], scan, detections, camera)
        out = Twist()
        out.linear.x, out.angular.z = float(v), float(w)
        self.cmd.publish(out)
        self.report.publish(String(data=f'{self.status} {self.mission.state}'))
        self.publish_markers()
        if self.status != 'RUNNING':
            self.get_logger().info(f'{self.status}: {self.mission.log[-1] if self.mission.log else ""}')


    # ---- things to look at in RViz
    def draw(self, frame, detections, header):
        """Camera image with every detected chair boxed: green = judged red, grey = not red."""
        shown = frame.copy()
        for d in detections:
            u0, v0, u1, v1 = (int(v) for v in d['box'])
            colour = (0, 200, 0) if d['red'] else (160, 160, 160)
            cv2.rectangle(shown, (u0, v0), (u1, v1), colour, 2)
            r = d['range_floor'] if d['range_floor'] is not None else d['range_height']
            label = ('RED ' if d['red'] else 'chair ') + (f'{r:.2f}m' if r is not None else 'no range')
            cv2.putText(shown, f'{label} {math.degrees(d["bearing"]):+.0f}deg', (u0, max(v0 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        cv2.putText(shown, f'{self.mission.state}  {self.status}', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 2)
        out = Image(header=header, height=480, width=640, encoding='bgr8', step=640 * 3)
        out.data = np.ascontiguousarray(shown).tobytes()
        self.picture.publish(out)

    def publish_map(self):
        log = self.mission.nav.grid.log
        cells = np.full(log.shape, -1, np.int8)
        cells[log < -0.1] = 0
        cells[log > G.OCCUPIED] = 100
        m = OccupancyGrid()
        m.header.frame_id, m.header.stamp = 'odom', self.get_clock().now().to_msg()
        m.info.resolution, m.info.width, m.info.height = float(G.RES), int(G.CELLS), int(G.CELLS)
        m.info.origin.position.x = m.info.origin.position.y = float(-G.HALF)
        m.info.origin.orientation.w = 1.0
        m.data = cells.flatten().tolist()
        self.map.publish(m)
        # the same obstacles as cubes: RViz's Map display fails on some graphics drivers
        cube = Marker()
        cube.header.frame_id, cube.header.stamp, cube.ns, cube.id = 'odom', m.header.stamp, 'map', 0
        cube.type = Marker.CUBE_LIST
        cube.scale.x, cube.scale.y, cube.scale.z = float(G.RES), float(G.RES), 0.3
        cube.pose.orientation.w, cube.color = 1.0, ColorRGBA(r=0.9, g=0.9, b=0.9, a=0.8)
        rows, cols = np.nonzero(cells == 100)
        cube.points = [Point(x=float(G.to_xy((r, c))[0]), y=float(G.to_xy((r, c))[1]), z=0.15)
                       for r, c in zip(rows, cols)]
        self.walls.publish(MarkerArray(markers=[cube]))

    def publish_markers(self):
        stamp = self.get_clock().now().to_msg()
        target = self.mission.tracker.target()
        out = MarkerArray()

        def marker(i, kind, rgb, size, alpha=0.9):
            m = Marker()
            m.header.frame_id, m.header.stamp, m.ns, m.id, m.type = 'odom', stamp, 'mission', i, kind
            m.scale.x, m.scale.y, m.scale.z = (float(v) for v in size)
            m.color = ColorRGBA(r=float(rgb[0]), g=float(rgb[1]), b=float(rgb[2]), a=float(alpha))
            m.pose.orientation.w = 1.0
            return m

        wipe = Marker()
        wipe.header.frame_id, wipe.action = 'odom', Marker.DELETEALL
        out.markers.append(wipe)
        for i, t in enumerate(self.mission.tracker.tracks):
            is_target = t is target
            body = marker(10 + 2 * i, Marker.CYLINDER, (1.0, 0.1, 0.1) if is_target else (0.6, 0.6, 0.6),
                          (0.45, 0.45, 0.9))
            body.pose.position.x, body.pose.position.y, body.pose.position.z = float(t.xy[0]), float(t.xy[1]), 0.45
            text = marker(11 + 2 * i, Marker.TEXT_VIEW_FACING, (1, 1, 1), (0, 0, 0.25))
            text.pose.position.x, text.pose.position.y, text.pose.position.z = float(t.xy[0]), float(t.xy[1]), 1.2
            text.text = f'{"TARGET " if is_target else ""}red {t.red_votes}/{t.votes}'
            out.markers += [body, text]
        path = self.mission.nav.path
        if len(path) > 1:
            line = marker(1, Marker.LINE_STRIP, (0.1, 0.8, 1.0), (0.05, 0, 0))
            line.points = [Point(x=float(p[0]), y=float(p[1]), z=0.05) for p in path]
            out.markers.append(line)
        out.markers.append(self._state_text(stamp, marker))
        self.markers.publish(out)

    def _state_text(self, stamp, marker):
        text = marker(2, Marker.TEXT_VIEW_FACING, (1, 1, 0), (0, 0, 0.4))
        pose = self.poses[-1][1]
        text.pose.position.x, text.pose.position.y, text.pose.position.z = float(pose[0]), float(pose[1]), 1.0
        text.text = self.mission.state
        return text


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
