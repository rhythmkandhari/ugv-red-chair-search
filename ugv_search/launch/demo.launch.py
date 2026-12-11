"""Everything in one command: Gazebo with the seeded room, the robot, odometry noise, the mission node, a scorer.

    ros2 launch ugv_search demo.launch.py seed:=7
    ros2 launch ugv_search demo.launch.py seed:=1014 gui:=true rviz:=true
"""
import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from launch_ros.actions import Node

from ugv_search.scene import generate, scene_sdf


def start(context):
    seed = int(LaunchConfiguration('seed').perform(context))
    scene = generate(seed)
    world = os.path.join(tempfile.gettempdir(), f'ugv_seed{seed}.world')
    with open(world, 'w') as f:
        f.write(scene_sdf(scene))
    sim_time = {'use_sim_time': True}
    share = get_package_share_directory('ugv_search')
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(get_package_share_directory('ugv_search'),
                                                       'launch', 'sim.launch.py')),
            launch_arguments={'world': world, 'seed': str(seed), 'yaw': str(scene['start_yaw']),
                              'gui': LaunchConfiguration('gui').perform(context),
                              'multiplier': LaunchConfiguration('multiplier').perform(context)}.items()),
        Node(package='ugv_search', executable='mission_node', output='screen', parameters=[sim_time]),
        Node(package='rviz2', executable='rviz2', output='log', parameters=[sim_time],
             arguments=['-d', os.path.join(share, 'rviz', 'demo.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz'))),
        Node(package='ugv_search', executable='score_node', output='screen',
             parameters=[sim_time, {'seed': seed}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('seed', default_value='7'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('multiplier', default_value='1.0'),
        DeclareLaunchArgument('rviz', default_value='true'),
        OpaqueFunction(function=start),
    ])
