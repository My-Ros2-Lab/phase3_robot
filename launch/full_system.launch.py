"""
full_system.launch.py  — Everything at once.

Launches:
  1. Gazebo + robot + EKF (gazebo.launch.py)
  2. SLAM (default), or Nav2 with a saved map (mode:=nav)
  3. AI nodes: YOLO, PyTorch, TF Lite, ONNX, LLM
  4. Integrated AI node

This is heavy. On a small PC, switch off what you do not need:
  ros2 launch phase3_robot full_system.launch.py gui:=false \\
      use_pytorch:=false use_tflite:=false use_llm:=false

Usage:
  ros2 launch phase3_robot full_system.launch.py
  ros2 launch phase3_robot full_system.launch.py mode:=nav
  ros2 launch phase3_robot full_system.launch.py cpp:=true
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction
from launch.conditions import LaunchConfigurationEquals
from launch.substitutions import LaunchConfiguration
from phase3_robot.launch_utils import ai_node, common_arguments, enabled, include


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')

    switches = [
        DeclareLaunchArgument(
            f'use_{name}', default_value='true',
            description=f'Start the {name} node')
        for name in ('yolo', 'pytorch', 'tflite', 'onnx', 'llm', 'fusion')]

    # The models share one CPU with Gazebo: 1 image per second and 1 thread each
    return LaunchDescription(common_arguments(rate='1.0', threads='1') + switches + [
        DeclareLaunchArgument(
            'mode', default_value='slam', choices=['slam', 'nav'],
            description='slam = make a map, nav = navigate with a saved map'),
        DeclareLaunchArgument('ollama_url', default_value='http://localhost:11434'),
        DeclareLaunchArgument('model_name', default_value='mistral'),

        # ── 1. Gazebo simulation + EKF ────────────────────────────────
        include('gazebo.launch.py',
                use_sim_time=use_sim_time, gui=LaunchConfiguration('gui')),

        # ── 2. SLAM or Nav2 ───────────────────────────────────────────
        GroupAction(
            [include('slam.launch.py', use_sim_time=use_sim_time)],
            condition=LaunchConfigurationEquals('mode', 'slam')),
        GroupAction(
            [include('navigation.launch.py', use_sim_time=use_sim_time,
                     rviz=LaunchConfiguration('gui'))],
            condition=LaunchConfigurationEquals('mode', 'nav')),

        # ── 3. AI nodes ───────────────────────────────────────────────
        ai_node('yolo',    condition=enabled('use_yolo')),
        ai_node('pytorch', condition=enabled('use_pytorch')),
        ai_node('tflite',  condition=enabled('use_tflite')),
        ai_node('onnx',    condition=enabled('use_onnx')),
        ai_node('llm', vision=False, condition=enabled('use_llm'),
                params={'ollama_url': LaunchConfiguration('ollama_url'),
                        'model_name': LaunchConfiguration('model_name')}),

        # ── 4. Integrated AI fusion node ──────────────────────────────
        ai_node('integrated_ai', vision=False, condition=enabled('use_fusion')),
    ])
