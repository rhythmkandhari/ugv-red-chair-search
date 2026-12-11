from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():


    bringup_dir = get_package_share_directory('testbed_bringup')
    nav_pkg_dir = get_package_share_directory('testbed_navigation')

    map_file = os.path.join(bringup_dir, 'maps', 'testbed_world.yaml')
    amcl_params = os.path.join(nav_pkg_dir, 'config', 'amcl_params.yaml')

    # map_server = Node(
    #     package='nav2_map_server',
    #     executable='map_server',
    #     name='map_server',
    #     output='screen',
    #     parameters=[{
    #         'yaml_filename': map_file,
    #         'use_sim_time': True
    #     }]
    # )

    amcl = Node(
        package='nav2_amcl',
        executable='amcl',
        name='amcl',
        output='screen',
        parameters=[amcl_params]
    )

    lifecycle_manager = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_localization',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'autostart': True,
            'node_names': ['amcl']#'map_server', 'amcl']
        }]
    )

    return LaunchDescription([
        # map_server,
        amcl,
        lifecycle_manager,
    ])

