from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():

    pkg_dir = get_package_share_directory('testbed_navigation')

    # Paths to your existing launch files
    map_launch = os.path.join(pkg_dir, 'launch', 'map_loader.launch.py')
    localization_launch = os.path.join(pkg_dir, 'launch', 'localization.launch.py')
    navigation_launch = os.path.join(pkg_dir, 'launch', 'navigation.launch.py')

    return LaunchDescription([

        # 1. Map Loader
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(map_launch)
        ),

        # 2. Localization (AMCL)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(localization_launch)
        ),

        # 3. Navigation (Planner + Controller + BT)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(navigation_launch)
        ),
    ])
