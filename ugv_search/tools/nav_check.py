#!/usr/bin/env python3
"""Drive to a far goal in seeded rooms and report clearance from the true poses.

    python3 tools/nav_check.py 1 2 3

The goal and the clearance check use ground truth; the navigator sees only /scan and /odom.
Needs the workspace built and sourced.
"""
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque

import rclpy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from ugv_search.navigator import Navigator
from ugv_search.scene import ARENA, generate, radius, scene_sdf

TIME_LIMIT = 120.0
# robot outline relative to base_footprint (x forward, y left), m
OUTLINE = [(x / 100, y / 100) for x in range(-18, 19, 3) for y in (-20.5, 20.5)] + \
          [(x, y / 100) for x in (-0.176, 0.175) for y in range(-20, 21, 3)]


def clearance(robot, objects):
    """Smallest gap between the robot outline and any object or wall, m."""
    x, y, yaw = robot
    c, s = math.cos(yaw), math.sin(yaw)
    best = math.inf
    for lx, ly in OUTLINE:
        px, py = x + c * lx - s * ly, y + s * lx + c * ly
        best = min(best, ARENA / 2 - abs(px), ARENA / 2 - abs(py))
        for o in objects:
            dx, dy = px - o['x'], py - o['y']
            if o['kind'] == 'cylinder':
                d = math.hypot(dx, dy) - o['size'][0] / 2
            else:  # box in the object's own frame
                co, so = math.cos(o['yaw']), math.sin(o['yaw'])
                qx = abs(co * dx + so * dy) - o['size'][0] / 2
                qy = abs(-so * dx + co * dy) - o['size'][1] / 2
                d = math.hypot(max(qx, 0), max(qy, 0)) + min(max(qx, qy), 0)
            best = min(best, d)
    return best


def pick_goal(seed, objects):
    rng = random.Random(seed + 1000)
    points = [(rng.uniform(-3.4, 3.4), rng.uniform(-3.4, 3.4)) for _ in range(500)]
    free = [p for p in points
            if all(math.dist(p, (o['x'], o['y'])) > radius(o) + 0.4 for o in objects)]
    return max(free, key=lambda p: math.hypot(*p))


def yaw_of(q):
    return 2 * math.atan2(q.z, q.w)


def run(seed, folder):
    scene = generate(seed)
    objects, yaw0 = scene['objects'], scene['start_yaw']
    world = os.path.join(folder, f'seed{seed}.world')
    with open(world, 'w') as f:
        f.write(scene_sdf(scene))
    log = open(os.path.join(folder, f'seed{seed}.log'), 'w')
    sim = subprocess.Popen(['ros2', 'launch', 'ugv_search', 'sim.launch.py', f'world:={world}',
                            f'yaw:={yaw0}', f'seed:={seed}'],
                           stdout=log, stderr=log, start_new_session=True)
    node = rclpy.create_node('nav_check',
                             parameter_overrides=[Parameter('use_sim_time', value=True)])
    poses = deque(maxlen=100)  # (stamp, noisy pose)
    latest = {}

    def on_odom(m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p = m.pose.pose
        poses.append((t, (p.position.x, p.position.y, yaw_of(p.orientation))))

    def on_truth(m):
        if 'testbed' in m.name:
            p = m.pose[m.name.index('testbed')]
            latest['truth'] = (p.position.x, p.position.y, yaw_of(p.orientation))

    node.create_subscription(Odometry, 'odom', on_odom, 50)
    node.create_subscription(ModelStates, '/gazebo/model_states', on_truth, 10)
    node.create_subscription(LaserScan, 'scan', lambda m: latest.__setitem__('scan', m),
                             qos_profile_sensor_data)
    cmd = node.create_publisher(Twist, 'cmd_vel', 10)

    goal = pick_goal(seed, objects)
    c, s = math.cos(yaw0), math.sin(yaw0)  # world -> odom: the robot starts at odom zero
    goal_odom = (c * goal[0] + s * goal[1], -s * goal[0] + c * goal[1])

    nav = Navigator()
    started = used_scan = None
    lowest, arrived, step_ms, next_step, elapsed = math.inf, False, [], 0.0, 0.0
    wall_limit = time.time() + 400
    trace = open(os.path.join(folder, f'seed{seed}.csv'), 'w')  # for failure analysis
    trace.write('t,true_x,true_y,true_yaw,odom_x,odom_y,odom_yaw,v,w,path_end_miss,clearance\n')
    try:
        while time.time() < wall_limit and elapsed < TIME_LIMIT and not arrived:
            rclpy.spin_once(node, timeout_sec=0.02)
            if not (poses and 'scan' in latest and 'truth' in latest):
                continue
            now = node.get_clock().now().nanoseconds * 1e-9
            if now == 0 or now < next_step:
                continue
            started = started or now
            elapsed, next_step = now - started, now + 0.1
            t0 = time.perf_counter()
            msg = latest['scan']
            scan = ([msg.angle_min + i * msg.angle_increment for i in range(len(msg.ranges))],
                    msg.ranges, msg.range_max)
            if msg is not used_scan:  # add each scan to the map once, at the pose it was taken
                stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                nav.grid.update(min(poses, key=lambda p: abs(p[0] - stamp))[1], *scan)
                used_scan = msg
            v, w, arrived = nav.step(now, poses[-1][1], scan, goal_odom)
            step_ms.append((time.perf_counter() - t0) * 1000)
            out = Twist()
            out.linear.x, out.angular.z = float(v), float(w)
            cmd.publish(out)
            gap = clearance(latest['truth'], objects)
            lowest = min(lowest, gap)
            end_miss = math.dist(nav.path[-1], goal_odom) if nav.path else 0.0
            row = (elapsed, *latest['truth'], *poses[-1][1], v, w, end_miss, gap)
            trace.write(','.join(f'{value:.3f}' for value in row) + '\n')
        cmd.publish(Twist())
    finally:
        trace.close()
        os.killpg(sim.pid, signal.SIGINT)
        try:
            sim.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(sim.pid, signal.SIGKILL)
        node.destroy_node()

    if not step_ms:
        print(f'seed {seed}: simulation never became ready, see {log.name}')
        return
    miss = math.dist(latest['truth'][:2], goal)
    print(f'seed {seed}: arrived={arrived} unreachable={nav.unreachable} sim_time={elapsed:.0f}s true_miss={miss:.2f}m '
          f'min_clearance={lowest:.2f}m step_ms mean={sum(step_ms) / len(step_ms):.0f} '
          f'max={max(step_ms):.0f} straight_line={math.hypot(*goal):.1f}m', flush=True)


def main():
    folder = tempfile.mkdtemp(prefix='nav_check_')
    print('worlds and logs in', folder)
    rclpy.init()
    for seed in map(int, sys.argv[1:] or ['1']):
        run(seed, folder)


if __name__ == '__main__':
    main()
