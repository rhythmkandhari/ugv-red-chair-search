from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():

    # map_file = '/home/mars/assignment_ws/src/l1-rhythmkandhari-main/testbed_bringup/maps/testbed_world.yaml'
    # params_file = '/home/mars/assignment_ws/src/testbed_navigation/config/nav2_params.yaml'

    bringup_dir = get_package_share_directory('testbed_bringup')
    nav_pkg_dir = get_package_share_directory('testbed_navigation')

    map_file = os.path.join(bringup_dir, 'maps', 'testbed_world.yaml')
    params_file = os.path.join(nav_pkg_dir, 'config', 'nav2_params.yaml')

    # map_server = Node(
    #     package='nav2_map_server',
    #     executable='map_server',
    #     name='map_server',
    #     parameters=[{'yaml_filename': map_file, 'use_sim_time': True}],
    #     output='screen'
    # )

    # amcl = Node(
    #     package='nav2_amcl',
    #     executable='amcl',
    #     name='amcl',
    #     parameters=[params_file],
    #     output='screen'
    # )

    controller = Node(
        package='nav2_controller',
        executable='controller_server',
        name='controller_server',
        parameters=[params_file],
        output='screen'
    )

    planner = Node(
        package='nav2_planner',
        executable='planner_server',
        name='planner_server',
        parameters=[params_file],
        output='screen'
    )

    bt_navigator = Node(
        package='nav2_bt_navigator',
        executable='bt_navigator',
        name='bt_navigator',
        parameters=[params_file],
        output='screen'
    )

    behavior = Node(
        package='nav2_behaviors',
        executable='behavior_server',
        name='behavior_server',
        parameters=[params_file],
        output='screen'
    )

    collision_monitor = Node(
        package='nav2_collision_monitor',
        executable='collision_monitor',
        name='collision_monitor',
        parameters=[params_file],
        output='screen'
    )

    lifecycle_manager = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_navigation',
        parameters=[{
            'use_sim_time': True,
            'autostart': True,
            'node_names': [
                # 'map_server',
                # 'amcl',
                'controller_server',
                'planner_server',
                'bt_navigator',
                'behavior_server',
                'collision_monitor'
            ]
        }],
        output='screen'
    )

    return LaunchDescription([
        # map_server,
        # amcl,
        controller,
        planner,
        bt_navigator,
        behavior,
        collision_monitor,
        lifecycle_manager
    ])




