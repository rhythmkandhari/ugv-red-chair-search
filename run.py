#!/usr/bin/env python3
"""Run one seeded closed-loop trial:  python run.py --seed 7   (needs the workspace built and sourced)."""
import argparse
import os

import rclpy

from ugv_search.trial import FIELDS, append_csv, run

p = argparse.ArgumentParser()
p.add_argument('--seed', type=int, default=7)
p.add_argument('--gui', action='store_true', help='show Gazebo')
p.add_argument('--csv', default='results/trials.csv')
p.add_argument('--image-noise', type=float, default=0.0, help='std of Gaussian pixel noise, 0-255')
p.add_argument('--odom-multiplier', type=float, default=1.0, help='scale the odometry errors')
p.add_argument('--weights', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 'ugv_search/models/chair_yolo11n.pt'))
a = p.parse_args()
rclpy.init()
row = run(a.seed, a.weights, gui=a.gui, image_noise=a.image_noise, odom_multiplier=a.odom_multiplier)
append_csv(a.csv, row)
print({k: row.get(k) for k in FIELDS})
