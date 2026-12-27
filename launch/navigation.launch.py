"""
navigation.launch.py  — Nav2 with a saved map (config/house_map.yaml).

Run AFTER gazebo.launch.py (it also starts the EKF).

A map of two rooms of the house is included. Make your own with
slam.launch.py to cover the whole house.

Usage:
  ros2 launch phase3_robot navigation.launch.py
  ros2 launch phase3_robot navigation.launch.py map:=/full/path/to/map.yaml
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def check_map(context):
    """Stop with a clear message instead of a long Nav2 error."""
    path = LaunchConfiguration('map').perform(context)
    if not os.path.isfile(path):
        raise RuntimeError(
            f'Map not found: {path}\n'
            'Make one: run slam.launch.py, drive around, then\n'
            '  ros2 run nav2_map_server map_saver_cli -f '
            '~/ros2_ws/src/phase3_robot/config/house_map\n'
            'and rebuild with colcon build --packages-select phase3_robot')
    return []


def generate_launch_description():
    pkg      = get_package_share_directory('phase3_robot')
    nav2_pkg = get_package_share_directory('nav2_bringup')

    use_sim_time = LaunchConfiguration('use_sim_time')

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument(
            'map',
            default_value=os.path.join(pkg, 'config', 'house_map.yaml'),
            description='Full path to map yaml'),
        DeclareLaunchArgument(
            'rviz', default_value='true', description='Open RViz'),
        OpaqueFunction(function=check_map),

        # Nav2 full stack (map server + AMCL + planner + controller + BT)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nav2_pkg, 'launch', 'bringup_launch.py')
            ),
            launch_arguments={
                'map':          LaunchConfiguration('map'),
                'use_sim_time': use_sim_time,
                'params_file':  os.path.join(pkg, 'config', 'nav2_params.yaml'),
            }.items(),
        ),

        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            condition=IfCondition(LaunchConfiguration('rviz')),
            arguments=['-d', os.path.join(
                nav2_pkg, 'rviz', 'nav2_default_view.rviz')],
            parameters=[{'use_sim_time': use_sim_time}],
        ),
    ])
