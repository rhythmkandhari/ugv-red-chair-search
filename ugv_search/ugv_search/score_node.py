"""ROS 2 node: when the mission reports, score it against ground truth and print the result.

Ground truth is read here only, never by the mission node.   ros2 run ugv_search score_node --ros-args -p seed:=7
"""
import math

import rclpy
from gazebo_msgs.msg import ModelStates
from rclpy.node import Node
from std_msgs.msg import String

from .clearance import clearance
from .labels import chair_views
from .mission import camera_pose
from .scene import generate


class ScoreNode(Node):
    def __init__(self):
        super().__init__('score_node')
        seed = self.declare_parameter('seed', 7).value
        self.objects = generate(seed)['objects']
        self.truth, self.lowest, self.done = None, math.inf, False
        self.create_subscription(ModelStates, '/gazebo/model_states', self.on_truth, 10)
        self.create_subscription(String, 'mission_status', self.on_status, 10)

    def on_truth(self, m):
        if 'testbed' in m.name:
            p = m.pose[m.name.index('testbed')]
            self.truth = (p.position.x, p.position.y, 2 * math.atan2(p.orientation.z, p.orientation.w))
            self.lowest = min(self.lowest, clearance(self.truth, self.objects))

    def on_status(self, m):
        word = m.data.split()[0]
        if self.done or word == 'RUNNING' or self.truth is None:
            return
        self.done = True
        red = next(v for v in chair_views(self.objects, camera_pose(self.truth)) if v['name'] == 'red_chair')
        bearing = math.degrees(red['bearing'])
        ok = word == 'TARGET_REACHED' and abs(red['range'] - 1.0) <= 0.2 and abs(bearing) <= 15 and self.lowest > 0
        self.get_logger().info(f'RESULT {"SUCCESS" if ok else "FAIL"}: reported {word}, true range {red["range"]:.2f} m '
                               f'(want 1.0 +-0.2), bearing {bearing:.1f} deg (want within 15), '
                               f'closest approach to anything {self.lowest:.2f} m')


def main():
    rclpy.init()
    rclpy.spin(ScoreNode())


if __name__ == '__main__':
    main()
