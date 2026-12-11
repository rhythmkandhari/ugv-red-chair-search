from glob import glob
from setuptools import setup

setup(
    name='ugv_search',
    version='0.1.0',
    packages=['ugv_search'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/ugv_search']),
        ('share/ugv_search', ['package.xml']),
        ('share/ugv_search/launch', glob('launch/*.py')),
        ('share/ugv_search/worlds', glob('worlds/*.world')),
        ('share/ugv_search/rviz', glob('rviz/*.rviz')),
        ('share/ugv_search/models', ['models/chair_yolo11n.pt']),
    ],
    entry_points={'console_scripts': ['odom_noise = ugv_search.odom_noise:main',
                                      'mission_node = ugv_search.mission_node:main',
                                      'score_node = ugv_search.score_node:main']},
)
