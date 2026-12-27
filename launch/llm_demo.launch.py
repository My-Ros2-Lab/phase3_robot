"""
llm_demo.launch.py — Gazebo + LLM node only (Ollama must be running).

Usage:
  ros2 launch phase3_robot llm_demo.launch.py
  ros2 topic pub --once /llm/command std_msgs/msg/String "{data: 'turn left'}"
"""
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from phase3_robot.launch_utils import demo


def generate_launch_description():
    return demo(
        'llm', vision=False,
        params={'ollama_url': LaunchConfiguration('ollama_url'),
                'model_name': LaunchConfiguration('model_name')},
        extra=[
            DeclareLaunchArgument(
                'ollama_url', default_value='http://localhost:11434'),
            DeclareLaunchArgument('model_name', default_value='mistral'),
        ])
