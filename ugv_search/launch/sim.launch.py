"""Gazebo + robot + noisy odometry.  ros2 launch ugv_search sim.launch.py world:=... gui:=true"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    gazebo_ros = get_package_share_directory('gazebo_ros')
    description = get_package_share_directory('testbed_description')
    here = get_package_share_directory('ugv_search')
    sim_time = {'use_sim_time': True}

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value=os.path.join(here, 'worlds', 'chair_test.world')),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('seed', default_value='0'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('multiplier', default_value='1.0'),
        # never try to fetch models over the network
        SetEnvironmentVariable('GAZEBO_MODEL_DATABASE_URI', ''),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(gazebo_ros, 'launch', 'gazebo.launch.py')),
            launch_arguments={'world': LaunchConfiguration('world'),
                              'gui': LaunchConfiguration('gui'),
                              # spawn while paused: inserting the robot while the LiDAR
                              # is casting rays sometimes segfaults gzserver
                              'pause': 'true'}.items()),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[sim_time, {'robot_description': ParameterValue(
                 Command(['xacro ', os.path.join(description, 'urdf', 'testbed.xacro')]),
                 value_type=str)}]),
        Node(package='gazebo_ros', executable='spawn_entity.py', output='screen',
             arguments=['-entity', 'testbed', '-topic', 'robot_description', '-unpause',
                        '-Y', LaunchConfiguration('yaw')]),
        Node(package='ugv_search', executable='odom_noise', output='screen',
             parameters=[sim_time, {'seed': ParameterValue(LaunchConfiguration('seed'), value_type=int),
                         'multiplier': ParameterValue(LaunchConfiguration('multiplier'), value_type=float)}]),
    ])
