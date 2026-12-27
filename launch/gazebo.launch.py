"""
gazebo.launch.py  — Spawn phase3_bot in the Gazebo house world, with the EKF.

The EKF is started here because it is the only node that publishes the
odom -> base_footprint transform. SLAM and Nav2 both need it.

Usage:
  ros2 launch phase3_robot gazebo.launch.py
  ros2 launch phase3_robot gazebo.launch.py gui:=false       # lighter, no window
  ros2 launch phase3_robot gazebo.launch.py x:=-3.0 y:=1.0   # other start point
"""
import os
from ament_index_python.packages import (
    PackageNotFoundError, get_package_share_directory)
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def gazebo_model_path() -> str:
    """House model (turtlebot3_gazebo) + Gazebo's own models (sun, ground)."""
    paths = []
    try:
        paths.append(os.path.join(
            get_package_share_directory('turtlebot3_gazebo'), 'models'))
    except PackageNotFoundError:
        raise RuntimeError(
            'turtlebot3_gazebo is missing (it contains the house). Install it: '
            'sudo apt install ros-humble-turtlebot3-gazebo')
    paths.append('/usr/share/gazebo-11/models')
    paths.append(os.environ.get('GAZEBO_MODEL_PATH', ''))
    return ':'.join(p for p in paths if p)


def generate_launch_description():
    pkg        = get_package_share_directory('phase3_robot')
    gazebo_ros = get_package_share_directory('gazebo_ros')

    use_sim_time = LaunchConfiguration('use_sim_time')
    xacro_file   = os.path.join(pkg, 'urdf', 'robot.xacro')

    # ParameterValue(value_type=str) is required: without it, launch tries to
    # read the URDF as YAML and fails on any comment that contains ": ".
    robot_description = ParameterValue(
        Command(['xacro ', xacro_file]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time', default_value='true',
            description='Use simulation clock'),
        DeclareLaunchArgument(
            'gui', default_value='true',
            description='Show the Gazebo window'),
        DeclareLaunchArgument(
            'world', default_value=os.path.join(pkg, 'worlds', 'house.world'),
            description='Full path to the world file'),
        # (-2, 1) is in the big room, 1 m from the nearest wall. Do not use
        # (0, 0): a wall is there, and Gazebo pushes the robot away from it.
        DeclareLaunchArgument('x', default_value='-2.0', description='Start x'),
        DeclareLaunchArgument('y', default_value='1.0', description='Start y'),

        SetEnvironmentVariable('GAZEBO_MODEL_PATH', gazebo_model_path()),

        # ── Gazebo server + client ─────────────────────────────────────
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(gazebo_ros, 'launch', 'gazebo.launch.py')
            ),
            launch_arguments={
                'world':   LaunchConfiguration('world'),
                'gui':     LaunchConfiguration('gui'),
                'verbose': 'false',
                # /clock at 100 Hz, so the EKF can really run at 30 Hz
                'params_file': os.path.join(pkg, 'config', 'gazebo_params.yaml'),
            }.items(),
        ),

        # ── Robot state publisher (publishes /robot_description + TF) ──
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            parameters=[{
                'robot_description': robot_description,
                'use_sim_time': use_sim_time,
            }],
        ),

        # ── Spawn robot entity in Gazebo ───────────────────────────────
        Node(
            package='gazebo_ros',
            executable='spawn_entity.py',
            name='spawn_phase3_bot',
            arguments=[
                '-topic', 'robot_description',
                '-entity', 'phase3_bot',
                '-x', LaunchConfiguration('x'),
                '-y', LaunchConfiguration('y'),
                '-z', '0.05',
                '-timeout', '120',   # slow PCs need longer to load the house
            ],
            output='screen',
        ),

        # ── EKF (wheel odometry + IMU -> /odometry/filtered + TF) ──────
        Node(
            package='robot_localization',
            executable='ekf_node',
            name='ekf_filter_node',
            output='screen',
            parameters=[
                os.path.join(pkg, 'config', 'ekf_params.yaml'),
                {'use_sim_time': use_sim_time},
            ],
        ),
    ])
