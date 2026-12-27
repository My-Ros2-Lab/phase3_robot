"""launch_utils.py — Shared by the AI launch files."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def include(name: str, **arguments):
    """Include another launch file of this package."""
    path = os.path.join(
        get_package_share_directory('phase3_robot'), 'launch', name)
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(path), launch_arguments=arguments.items())


def common_arguments(rate: str = '5.0', threads: str = '2') -> list:
    return [
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument(
            'gui', default_value='true', description='Show the Gazebo window'),
        DeclareLaunchArgument(
            'cpp', default_value='false',
            description='true = C++ nodes, false = Python nodes'),
        DeclareLaunchArgument(
            'inference_rate', default_value=rate,
            description='Most images per second for each AI node'),
        DeclareLaunchArgument(
            'num_threads', default_value=threads,
            description='CPU threads for each AI model'),
    ]


def ai_node(name: str, params: dict = None, vision: bool = True, condition=None):
    """Start <name>_node.py, or <name>_node_cpp with cpp:=true."""
    cpp = LaunchConfiguration('cpp')
    parameters = {'use_sim_time': LaunchConfiguration('use_sim_time')}
    if vision:
        parameters['inference_rate'] = LaunchConfiguration('inference_rate')
        parameters['num_threads'] = LaunchConfiguration('num_threads')
    parameters.update(params or {})
    return Node(
        package='phase3_robot',
        executable=PythonExpression([
            f"'{name}_node_cpp' if '", cpp, f"'.lower() == 'true' else '{name}_node.py'"]),
        name=f'{name}_node',
        output='screen',
        parameters=[parameters],
        condition=condition,
    )


def demo(name: str, params: dict = None, vision: bool = True, extra: list = None):
    """Gazebo + one AI node."""
    return LaunchDescription(
        common_arguments() + (extra or []) + [
            include('gazebo.launch.py',
                    use_sim_time=LaunchConfiguration('use_sim_time'),
                    gui=LaunchConfiguration('gui')),
            ai_node(name, params, vision),
        ])


def enabled(argument: str) -> IfCondition:
    return IfCondition(LaunchConfiguration(argument))
