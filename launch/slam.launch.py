"""
slam.launch.py  — Online SLAM with slam_toolbox (async mapping mode).

Run AFTER gazebo.launch.py. Drive the robot around to build the map:
  ros2 run teleop_twist_keyboard teleop_twist_keyboard
then save it:
  ros2 run nav2_map_server map_saver_cli -f ~/ros2_ws/src/phase3_robot/config/house_map

Usage:
  ros2 launch phase3_robot slam.launch.py
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('phase3_robot')

    use_sim_time = LaunchConfiguration('use_sim_time')
    slam_params  = os.path.join(pkg, 'config', 'slam_params.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time', default_value='true',
            description='Use simulation clock'),

        Node(
            package='slam_toolbox',
            executable='async_slam_toolbox_node',
            name='slam_toolbox',
            output='screen',
            parameters=[
                slam_params,
                {'use_sim_time': use_sim_time},
            ],
        ),
    ])
