"""
pytorch_demo.launch.py — Gazebo + PyTorch node only.

Usage:
  ros2 launch phase3_robot pytorch_demo.launch.py
  ros2 launch phase3_robot pytorch_demo.launch.py cpp:=true inference_rate:=2.0
"""
from phase3_robot.launch_utils import demo


def generate_launch_description():
    return demo('pytorch')
