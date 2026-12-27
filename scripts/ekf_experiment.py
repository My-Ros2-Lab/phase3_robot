#!/usr/bin/env python3
"""
ekf_experiment.py — Compare wheel odometry and the EKF with the true position.

Drives the robot through a list of Nav2 goals and writes a CSV file.
Usage (each in its own terminal, after "source ~/ros2_ws/install/setup.bash"):
  python3 ekf_experiment.py --world          # writes ~/house_truth.world
  ros2 launch phase3_robot gazebo.launch.py world:=$HOME/house_truth.world
  ros2 launch phase3_robot navigation.launch.py
  python3 ekf_experiment.py --laps 2         # writes ~/ekf_run.csv
"""
import argparse
import csv
import math
import os
import time

GOALS = [(1.0, 0.0), (0.6, 1.9), (-1.2, 1.7), (-4.2, 1.3), (-4.2, 0.0), (-1.6, -0.2)]
PLUGIN = ('<plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so">'
          '<ros><namespace>/</namespace></ros><update_rate>20.0</update_rate></plugin>\n  </world>')


def write_world():
    from ament_index_python.packages import get_package_share_directory
    src = os.path.join(get_package_share_directory('phase3_robot'), 'worlds', 'house.world')
    out = os.path.expanduser('~/house_truth.world')
    with open(src, encoding='utf-8') as f:
        text = f.read().replace('</world>', PLUGIN)
    with open(out, 'w', encoding='utf-8') as f:
        f.write(text)
    print('Written:', out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--world', action='store_true')
    p.add_argument('--laps', type=int, default=2)
    p.add_argument('--out', default=os.path.expanduser('~/ekf_run.csv'))
    a = p.parse_args()
    if a.world:
        return write_world()

    import rclpy
    from gazebo_msgs.msg import ModelStates
    from nav2_msgs.action import NavigateToPose
    from nav_msgs.msg import Odometry
    from rclpy.action import ActionClient
    from rclpy.parameter import Parameter

    rclpy.init()
    n = rclpy.create_node('ekf_experiment', parameter_overrides=[Parameter('use_sim_time', value=True)])
    last, rows = {}, []

    def pose(q):
        yaw = math.atan2(2 * (q.orientation.w * q.orientation.z + q.orientation.x * q.orientation.y),
                         1 - 2 * (q.orientation.y ** 2 + q.orientation.z ** 2))
        return q.position.x, q.position.y, yaw

    def truth(m):
        if 'phase3_bot' not in m.name:
            return
        last['true'] = pose(m.pose[m.name.index('phase3_bot')])
        if 'wheel' in last and 'ekf' in last:
            rows.append([n.get_clock().now().nanoseconds / 1e9, *last['true'], *last['wheel'], *last['ekf']])

    n.create_subscription(Odometry, '/odom', lambda m: last.__setitem__('wheel', pose(m.pose.pose)), 10)
    n.create_subscription(Odometry, '/odometry/filtered', lambda m: last.__setitem__('ekf', pose(m.pose.pose)), 10)
    n.create_subscription(ModelStates, '/model_states', truth, 10)
    nav = ActionClient(n, NavigateToPose, 'navigate_to_pose')
    print('Waiting for Nav2...'); nav.wait_for_server()
    ok = 0
    for i, (x, y) in enumerate(GOALS * a.laps):
        for attempt in range(20):
            g = NavigateToPose.Goal()
            g.pose.header.frame_id = 'map'
            g.pose.pose.position.x, g.pose.pose.position.y = float(x), float(y)
            g.pose.pose.orientation.w = 1.0
            f = nav.send_goal_async(g)
            rclpy.spin_until_future_complete(n, f)
            if f.result().accepted:
                break
            time.sleep(2)
        r = f.result().get_result_async()
        rclpy.spin_until_future_complete(n, r, timeout_sec=150)
        ok += r.done() and r.result().status == 4
        print(f'Goal {i + 1}/{len(GOALS) * a.laps}: {"reached" if r.done() and r.result().status == 4 else "NOT reached"}', flush=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time_s'] + [f'{s}_{c}' for s in ('true', 'wheel', 'ekf') for c in ('x', 'y', 'yaw')])
        w.writerows(rows)
    print(f'{ok} goals reached, {len(rows)} samples in {a.out}')


if __name__ == '__main__':
    main()
