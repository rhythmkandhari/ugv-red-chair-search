"""One closed-loop trial: launch the seeded room, run the mission, score it with ground truth.

Ground truth (model_states, scene objects) is used only to score, never by the mission.
"""
import csv
import math
import os
import signal
import subprocess
import tempfile
import time
from collections import deque

import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String

from .clearance import clearance
from .labels import chair_views
from .mission import TIME_LIMIT, Mission, camera_pose
from .perception import Perception
from .scene import generate, scene_sdf

FIELDS = ['seed', 'reported', 'success', 'sim_time_s', 'range_m', 'bearing_deg', 'range_ok',
          'bearing_ok', 'time_ok', 'collided', 'min_clearance_m', 'wrong_chair', 'detector_ms_mean',
          'perception_ms_p95', 'mission_ms_max', 'loop_hz', 'light', 'image_noise', 'odom_x', 'note']


def yaw_of(q):
    return 2 * math.atan2(q.z, q.w)


def run(seed, weights, folder=None, gui=False, image_noise=0.0, odom_multiplier=1.0):
    folder = folder or tempfile.mkdtemp(prefix='trial_')
    scene = generate(seed)
    objects, yaw0 = scene['objects'], scene['start_yaw']
    world = os.path.join(folder, f'seed{seed}.world')
    with open(world, 'w') as f:
        f.write(scene_sdf(scene))
    log = open(os.path.join(folder, f'seed{seed}.log'), 'w')
    sim = subprocess.Popen(['ros2', 'launch', 'ugv_search', 'sim.launch.py', f'world:={world}',
                            f'yaw:={yaw0}', f'seed:={seed}', f'gui:={str(gui).lower()}',
                            f'multiplier:={odom_multiplier}'],
                           stdout=log, stderr=log, start_new_session=True)
    node = rclpy.create_node('trial', parameter_overrides=[Parameter('use_sim_time', value=True)])
    poses, latest = deque(maxlen=200), {}
    rng = np.random.default_rng(seed)

    def on_odom(m):
        p = m.pose.pose
        poses.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9,
                      (p.position.x, p.position.y, yaw_of(p.orientation))))

    def on_truth(m):
        if 'testbed' in m.name:
            p = m.pose[m.name.index('testbed')]
            latest['truth'] = (p.position.x, p.position.y, yaw_of(p.orientation))

    node.create_subscription(Odometry, 'odom', on_odom, 50)
    node.create_subscription(ModelStates, '/gazebo/model_states', on_truth, 10)
    node.create_subscription(LaserScan, 'scan', lambda m: latest.__setitem__('scan', m),
                             qos_profile_sensor_data)
    node.create_subscription(Image, 'camera/image_raw', lambda m: latest.__setitem__('image', m),
                             qos_profile_sensor_data)
    cmd = node.create_publisher(Twist, 'cmd_vel', 10)
    report = node.create_publisher(String, 'mission_status', 10)

    perception = Perception(weights)
    perception.process(np.zeros((480, 640, 3), np.uint8))
    mission = Mission()
    used_scan = used_image = None
    status, elapsed, started, next_step = 'RUNNING', 0.0, None, 0.0
    lowest, perception_ms, mission_ms, detector_ms, steps = math.inf, [], [], [], 0
    wall_end = time.time() + 400
    trace = open(os.path.join(folder, f'seed{seed}_trace.csv'), 'w')
    trace.write('t,state,true_x,true_y,true_yaw,v,w\n')
    try:
        while time.time() < wall_end and status == 'RUNNING' and elapsed < TIME_LIMIT + 2:
            rclpy.spin_once(node, timeout_sec=0.01)
            if not (poses and 'scan' in latest and 'truth' in latest and 'image' in latest):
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
            if msg is not used_scan:
                stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                mission.nav.grid.update(min(poses, key=lambda p: abs(p[0] - stamp))[1], *scan)
                used_scan = msg
            detections = camera = None
            image = latest['image']
            if image is not used_image:
                used_image = image
                stamp = image.header.stamp.sec + image.header.stamp.nanosec * 1e-9
                camera = camera_pose(min(poses, key=lambda p: abs(p[0] - stamp))[1])
                frame = np.frombuffer(image.data, np.uint8).reshape(image.height, image.width, 3)[:, :, ::-1]
                frame = np.ascontiguousarray(frame)
                if image_noise > 0:
                    frame = np.clip(frame + rng.normal(0, image_noise, frame.shape), 0, 255).astype(np.uint8)
                detections = perception.process(frame)
                detector_ms.append(perception.times['detector_ms'])
                perception_ms.append(sum(perception.times.values()))
            t1 = time.perf_counter()
            v, w, status = mission.step(now, poses[-1][1], scan, detections, camera)
            mission_ms.append((time.perf_counter() - t1) * 1000)
            steps += 1
            out = Twist()
            out.linear.x, out.angular.z = float(v), float(w)
            cmd.publish(out)
            report.publish(String(data=f'{status} {mission.state} t={elapsed:.1f}s'))
            lowest = min(lowest, clearance(latest['truth'], objects))
            trace.write(f'{elapsed:.2f},{mission.state},{latest["truth"][0]:.3f},{latest["truth"][1]:.3f},'
                        f'{latest["truth"][2]:.3f},{v:.2f},{w:.2f}\n')
        cmd.publish(Twist())
        report.publish(String(data=status))  # final word: TARGET_REACHED or TARGET_NOT_FOUND
        for _ in range(5):  # let the robot settle before measuring
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        trace.close()
        os.killpg(sim.pid, signal.SIGINT)
        try:
            sim.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(sim.pid, signal.SIGKILL)
        node.destroy_node()

    row = {'seed': seed, 'reported': status, 'sim_time_s': round(elapsed, 1), 'light': scene['light'],
           'image_noise': image_noise, 'odom_x': odom_multiplier, 'note': ' | '.join(
               f'{t}s {s}: {m}' for t, s, m in mission.log[-6:])}
    if not steps:
        row.update(success=False, note='simulation never became ready, see ' + log.name)
        return row
    cam = camera_pose(latest['truth'])
    views = {v['name']: v for v in chair_views(objects, cam)}
    red = views['red_chair']
    nearest_other = min((v['range'] for n, v in views.items() if n != 'red_chair'), default=math.inf)
    row.update(range_m=round(red['range'], 3), bearing_deg=round(math.degrees(red['bearing']), 1),
               range_ok=abs(red['range'] - 1.0) <= 0.2, bearing_ok=abs(math.degrees(red['bearing'])) <= 15,
               time_ok=elapsed < 120, collided=lowest <= 0.0, min_clearance_m=round(lowest, 3),
               wrong_chair=status == 'TARGET_REACHED' and nearest_other < red['range'],
               detector_ms_mean=round(float(np.mean(detector_ms)), 1) if detector_ms else None,
               perception_ms_p95=round(float(np.percentile(perception_ms, 95)), 1) if perception_ms else None,
               mission_ms_max=round(max(mission_ms), 1),
               loop_hz=round(steps / max(elapsed, 1e-9), 1))
    row['success'] = bool(status == 'TARGET_REACHED' and row['range_ok'] and row['bearing_ok']
                          and row['time_ok'] and not row['collided'])
    return row


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k) for k in FIELDS})
