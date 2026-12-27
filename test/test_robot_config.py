"""
Checks that the robot description and the config files fit together.
These are the mistakes that only show up as strange behaviour in Gazebo.
"""
import os
import re
import subprocess
import xml.etree.ElementTree as ET

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_yaml(name):
    with open(os.path.join(ROOT, 'config', name), encoding='utf-8') as f:
        return yaml.safe_load(f)


@pytest.fixture(scope='module')
def robot(tmp_path_factory):
    """Run xacro on the source files, so the package need not be installed."""
    tmp = tmp_path_factory.mktemp('urdf')
    for name in os.listdir(os.path.join(ROOT, 'urdf')):
        with open(os.path.join(ROOT, 'urdf', name), encoding='utf-8') as f:
            text = f.read().replace('$(find phase3_robot)/urdf', str(tmp))
        (tmp / name).write_text(text, encoding='utf-8')
    urdf = subprocess.run(
        ['xacro', str(tmp / 'robot.xacro')],
        check=True, capture_output=True, text=True).stdout
    return ET.fromstring(urdf)


def plugin(robot, filename):
    found = [p for p in robot.iter('plugin') if p.get('filename') == filename]
    assert len(found) == 1, f'{filename}: found {len(found)}'
    return found[0]


def joint_z(robot, name):
    joint = robot.find(f"joint[@name='{name}']")
    return float(joint.find('origin').get('xyz').split()[2])


def test_every_joint_connects_existing_links(robot):
    links = {link.get('name') for link in robot.findall('link')}
    children = [j.find('child').get('link') for j in robot.findall('joint')]
    for joint in robot.findall('joint'):
        assert joint.find('parent').get('link') in links
        assert joint.find('child').get('link') in links
    # One root, and no link with two parents
    assert len(children) == len(set(children))
    assert links - set(children) == {'base_footprint'}


def test_wheel_geometry_matches_plugin(robot):
    drive = plugin(robot, 'libgazebo_ros_diff_drive.so')
    y = {n: float(robot.find(f"joint[@name='{n}_wheel_joint']/origin")
                  .get('xyz').split()[1]) for n in ('left', 'right')}
    radius = float(robot.find(
        "link[@name='left_wheel']/collision/geometry/cylinder").get('radius'))
    assert float(drive.findtext('wheel_separation')) == pytest.approx(y['left'] - y['right'])
    assert float(drive.findtext('wheel_diameter')) == pytest.approx(2 * radius)


def test_only_the_ekf_publishes_odom_tf(robot):
    drive = plugin(robot, 'libgazebo_ros_diff_drive.so')
    ekf = load_yaml('ekf_params.yaml')['ekf_filter_node']['ros__parameters']
    assert drive.findtext('publish_odom') == 'true'
    assert drive.findtext('publish_odom_tf') == 'false'
    assert ekf['publish_tf'] is True
    assert ekf['base_link_frame'] == drive.findtext('robot_base_frame')
    assert ekf['odom0'].lstrip('/') == drive.findtext('odometry_topic')


def test_ekf_reads_the_imu_topic(robot):
    remap = plugin(robot, 'libgazebo_ros_imu_sensor.so').findtext('ros/remapping')
    ekf = load_yaml('ekf_params.yaml')['ekf_filter_node']['ros__parameters']
    assert remap == '~/out:=' + ekf['imu0'].lstrip('/')


def test_clock_is_fast_enough_for_the_ekf():
    """With simulation time, the EKF cannot run faster than /clock."""
    ekf = load_yaml('ekf_params.yaml')['ekf_filter_node']['ros__parameters']
    clock = load_yaml('gazebo_params.yaml')['gazebo']['ros__parameters']
    assert clock['publish_rate'] >= 2 * ekf['frequency']


def test_ekf_matrix_sizes():
    ekf = load_yaml('ekf_params.yaml')['ekf_filter_node']['ros__parameters']
    assert len(ekf['odom0_config']) == len(ekf['imu0_config']) == 15
    assert len(ekf['process_noise_covariance']) == 225
    assert len(ekf['initial_estimate_covariance']) == 225


def test_nothing_on_the_robot_blocks_the_lidar(robot):
    wheel = float(robot.find(
        "link[@name='left_wheel']/collision/geometry/cylinder").get('radius'))
    assert joint_z(robot, 'left_wheel_joint') + wheel < joint_z(robot, 'lidar_joint') - 0.02
    size = float(robot.find(
        "link[@name='camera_link']/collision/geometry/box").get('size').split()[2])
    assert joint_z(robot, 'camera_joint') + size / 2 < joint_z(robot, 'lidar_joint') - 0.02


def test_lidar_range_matches_slam_and_amcl(robot):
    lidar = float(robot.findtext(".//sensor[@name='lidar_sensor']/ray/range/max"))
    slam = load_yaml('slam_params.yaml')['slam_toolbox']['ros__parameters']
    amcl = load_yaml('nav2_params.yaml')['amcl']['ros__parameters']
    assert slam['max_laser_range'] == lidar
    assert amcl['laser_max_range'] == lidar


def test_nav2_uses_humble_names():
    nav2 = load_yaml('nav2_params.yaml')
    behaviors = nav2['behavior_server']['ros__parameters']['behavior_plugins']
    assert 'backup' in behaviors, 'the default behavior tree calls "backup"'
    assert all(b in nav2['behavior_server']['ros__parameters'] for b in behaviors)
    assert 'plugin_lib_names' not in nav2['bt_navigator']['ros__parameters']


def test_included_map_is_complete():
    house = load_yaml('house_map.yaml')
    assert not os.path.isabs(house['image']), 'the map must work on every PC'
    assert os.path.isfile(os.path.join(ROOT, 'config', house['image']))


def test_launch_files_wrap_robot_description():
    """Without ParameterValue, launch reads the URDF as YAML and fails."""
    for name in ('gazebo.launch.py', 'display.launch.py'):
        with open(os.path.join(ROOT, 'launch', name), encoding='utf-8') as f:
            assert re.search(r'ParameterValue\(\s*Command\(', f.read()), name
