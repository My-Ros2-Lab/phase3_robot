"""
display.launch.py  — Visualise phase3_bot in RViz without Gazebo.
Useful for inspecting the URDF / xacro structure.

Usage:
  ros2 launch phase3_robot display.launch.py
In RViz: set Fixed Frame to base_footprint, then Add -> RobotModel
(Description Topic: /robot_description).
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg        = get_package_share_directory('phase3_robot')
    xacro_file = os.path.join(pkg, 'urdf', 'robot.xacro')

    # value_type=str: do not let launch read the URDF as YAML
    robot_description = ParameterValue(
        Command(['xacro ', xacro_file]), value_type=str)

    return LaunchDescription([
        # Publish robot description + joint states
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
        ),
        # GUI slider for joint values
        Node(
            package='joint_state_publisher_gui',
            executable='joint_state_publisher_gui',
            name='joint_state_publisher_gui',
        ),
        # RViz
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=[],
            output='screen',
        ),
    ])
