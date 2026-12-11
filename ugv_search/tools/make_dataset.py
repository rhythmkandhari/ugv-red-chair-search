#!/usr/bin/env python3
"""Capture auto-labelled camera frames from seeded rooms.

    python3 tools/make_dataset.py OUT_DIR --seeds 0-45 --views 40

Writes OUT_DIR/images, OUT_DIR/labels (YOLO format, one class: chair) and
OUT_DIR/manifest.csv. A static camera, identical to the robot's, is moved around each
room. Needs the workspace built and sourced.
"""
import argparse
import csv
import math
import os
import random
import signal
import subprocess
import tempfile

import cv2
import numpy as np
import rclpy
from gazebo_msgs.srv import SetEntityState
from sensor_msgs.msg import Image

from ugv_search.labels import CAMERA_Z, HEIGHT, HFOV, WIDTH, chair_views
from ugv_search.scene import ARENA, generate, radius, scene_sdf

MIN_VISIBLE = 0.2   # less than this but not nothing: ambiguous, the frame is skipped
BARELY = 0.03

CAMERA = f'''<model name="cam"><static>true</static><pose>0 0 {CAMERA_Z} 0 0 0</pose>
<link name="link"><sensor name="camera" type="camera"><always_on>true</always_on>
<update_rate>20</update_rate><camera><horizontal_fov>{HFOV}</horizontal_fov>
<image><width>{WIDTH}</width><height>{HEIGHT}</height><format>R8G8B8</format></image>
<clip><near>0.05</near><far>20</far></clip></camera>
<plugin name="p" filename="libgazebo_ros_camera.so"><camera_name>camera</camera_name></plugin>
</sensor></link></model>'''


def camera_poses(scene, count, rng):
    """Mostly aimed near a chair (any colour), some looking anywhere."""
    chairs = [o for o in scene['objects'] if o['kind'] == 'chair']
    reds = [o for o in chairs if o['name'] == 'red_chair']
    while count:
        target = rng.choice(chairs + reds)  # the red chair twice as often
        distance, around = rng.uniform(0.7, 6.0), rng.uniform(-math.pi, math.pi)
        x = target['x'] + distance * math.cos(around)
        y = target['y'] + distance * math.sin(around)
        if max(abs(x), abs(y)) > ARENA / 2 - 0.2:
            continue
        if any(math.hypot(x - o['x'], y - o['y']) < radius(o) + 0.1 for o in scene['objects']):
            continue
        if rng.random() < 0.15:
            yaw = rng.uniform(-math.pi, math.pi)
        else:
            yaw = math.atan2(target['y'] - y, target['x'] - x) + rng.uniform(-0.55, 0.55)
        count -= 1
        yield x, y, yaw


def capture(seed, views, folder, out, writer):
    scene = generate(seed)
    world = os.path.join(folder, f'seed{seed}.world')
    with open(world, 'w') as f:
        f.write(scene_sdf(scene, [CAMERA]))
    with open(os.path.join(folder, f'seed{seed}.log'), 'w') as log:
        sim = subprocess.Popen(['gzserver', world, '-slibgazebo_ros_init.so'],
                               stdout=log, stderr=log, start_new_session=True)
    node = rclpy.create_node('make_dataset')
    frames = []
    node.create_subscription(Image, '/camera/image_raw', frames.append, 1)
    mover = node.create_client(SetEntityState, '/gazebo/set_entity_state')

    def next_frame(after):
        while True:
            frames.clear()
            if sim.poll() is not None:
                raise RuntimeError(f'gzserver stopped, see {folder}/seed{seed}.log')
            rclpy.spin_once(node, timeout_sec=5.0)
            if frames:
                m = frames[-1]
                if m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 > after:
                    return m

    try:
        if not mover.wait_for_service(timeout_sec=60):
            raise RuntimeError('no set_entity_state service')
        stamp = next_frame(0).header.stamp
        now = stamp.sec + stamp.nanosec * 1e-9
        rng = random.Random(seed + 5000)
        kept = 0
        for pose in camera_poses(scene, views, rng):
            request = SetEntityState.Request()
            request.state.name = 'cam'
            p = request.state.pose
            p.position.x, p.position.y, p.position.z = pose[0], pose[1], CAMERA_Z
            p.orientation.z, p.orientation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
            future = mover.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=10)
            assert future.result().success
            m = next_frame(now + 0.2)  # rendered well after the move
            now = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

            chairs = chair_views(scene['objects'], pose)
            if any(BARELY < c['visible'] < MIN_VISIBLE for c in chairs):
                continue
            seen = [c for c in chairs if c['visible'] >= MIN_VISIBLE]
            name = f'seed{seed:04d}_{kept:03d}'
            kept += 1
            image = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)[:, :, ::-1]
            cv2.imwrite(os.path.join(out, 'images', name + '.png'), image)
            with open(os.path.join(out, 'labels', name + '.txt'), 'w') as f:
                for c in seen:
                    u0, v0, u1, v1 = c['box']
                    f.write(f'0 {(u0 + u1) / 2 / WIDTH:.6f} {(v0 + v1) / 2 / HEIGHT:.6f} '
                            f'{(u1 - u0) / WIDTH:.6f} {(v1 - v0) / HEIGHT:.6f}\n')
            red = next(c for c in chairs if c['name'] == 'red_chair')
            shown = red in seen
            writer.writerow({
                'image': name + '.png', 'seed': seed, 'light': round(scene['light'], 3),
                'cam_x': round(pose[0], 3), 'cam_y': round(pose[1], 3),
                'cam_yaw': round(pose[2], 3), 'n_chairs': len(seen), 'red_present': int(shown),
                'red_visible': round(red['visible'], 3) if shown else None,
                'red_range': round(red['range'], 3) if shown else None,
                'red_bearing_deg': round(math.degrees(red['bearing']), 2) if shown else None,
                'red_box_h': round(red['box'][3] - red['box'][1], 1) if shown else None})
        print(f'seed {seed}: kept {kept}/{views}', flush=True)
    finally:
        os.killpg(sim.pid, signal.SIGINT)
        try:
            sim.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(sim.pid, signal.SIGKILL)
        node.destroy_node()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out')
    parser.add_argument('--seeds', default='0-45')
    parser.add_argument('--views', type=int, default=40)
    args = parser.parse_args()
    first, last = (int(v) for v in args.seeds.split('-'))
    for sub in ('images', 'labels'):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    folder = tempfile.mkdtemp(prefix='dataset_')
    rclpy.init()
    fields = ['image', 'seed', 'light', 'cam_x', 'cam_y', 'cam_yaw', 'n_chairs', 'red_present',
              'red_visible', 'red_range', 'red_bearing_deg', 'red_box_h']
    with open(os.path.join(args.out, 'manifest.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for seed in range(first, last + 1):
            capture(seed, args.views, folder, args.out, writer)
            f.flush()


if __name__ == '__main__':
    main()
