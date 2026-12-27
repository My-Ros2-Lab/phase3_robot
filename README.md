# phase3_robot

A complete ROS 2 Humble robot in simulation: a differential-drive robot with
camera, LiDAR and IMU in a Gazebo house, with sensor fusion (EKF), mapping
(SLAM), navigation (Nav2) and AI nodes in Python and C++.

| AI node | Does | Model |
|---|---|---|
| YOLO | Finds objects in the camera image | YOLOv8n |
| PyTorch, TF Lite, ONNX | Say what the image shows | MobileNetV2, ResNet18 |
| LLM | Turns "turn left" into robot motion | Mistral 7B, with Ollama |
| Fusion | Combines all results into one report | - |

![Map made by the robot](docs/house_map.png)

*The included map, made by the robot with SLAM.*

![The robot drives to six goals with Nav2](docs/demo.gif)

## Results

All measured in the Gazebo simulation, in one run of 35 m with 12 navigation goals.

| | Wheels only | EKF (wheels + IMU) |
|---|---|---|
| Position error at the end | 2.99 m | 0.013 m |
| Largest position error | 6.33 m | 0.025 m |

![Path of the robot](docs/ekf_path.png)

The robot slips when it turns, so the wheels alone lose the direction. The
simulated IMU is almost perfect: expect a larger EKF error on a real robot.
Data: [docs/ekf_run.csv](docs/ekf_run.csv), made with `scripts/ekf_experiment.py`.

YOLOv8n as INT8 was 3.6x smaller and 1.4x faster than float32 on an Intel i5-7300U:

![INT8 against float32](docs/int8.png)

## 1. Install

You need Ubuntu 22.04 (or WSL2) with
[ROS 2 Humble](https://docs.ros.org/en/humble/Installation.html).

```bash
# Get the code (replace My-Ros2-Lab)
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/My-Ros2-Lab/phase3_robot.git

# ROS packages, including Gazebo, Nav2 and the house
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
sudo apt update && rosdep update
rosdep install --from-paths src/phase3_robot --ignore-src -y

# Build
colcon build --packages-select phase3_robot
source install/setup.bash
```

This is enough for the robot, SLAM and Nav2. For the AI nodes:

```bash
cd ~/ros2_ws/src/phase3_robot
sudo apt install -y python3-pip python3-venv
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip3 install -r requirements.txt
python3 scripts/prepare_models.py             # downloads and creates the models

cd ~/ros2_ws && colcon build --packages-select phase3_robot   # installs them
```

A node without its library or model still runs, but publishes empty results.

**C++ nodes** (optional) need extra libraries:

```bash
bash ~/ros2_ws/src/phase3_robot/scripts/install_cpp_libs.sh onnx torch
cd ~/ros2_ws && colcon build --packages-select phase3_robot --cmake-clean-cache
```

**LLM node** (optional) needs [Ollama](https://ollama.com) and about 5 GB of
free memory: `ollama pull mistral`. On a smaller PC, use
`ollama pull qwen2.5:1.5b` and add `model_name:=qwen2.5:1.5b` to the launch command.

## 2. Run it step by step

Go on only when a step works. Run `source ~/ros2_ws/install/setup.bash` in each
new terminal.

```bash
# A. Robot in Gazebo, with the EKF
ros2 launch phase3_robot gazebo.launch.py

# B. Navigate with the included map (second terminal).
#    Then click "Nav2 Goal" in RViz and a place on the map.
ros2 launch phase3_robot navigation.launch.py

# C. One AI node at a time (each starts Gazebo itself, so close A and B first)
ros2 launch phase3_robot yolo_demo.launch.py      # also: pytorch, tflite, onnx, llm
ros2 topic echo --full-length /yolo/detections_json
```

For the LLM demo:

```bash
ros2 topic pub --once /llm/command std_msgs/msg/String "{data: 'turn left'}"
```

### Make your own map

The included map covers two rooms. To map the whole house, start step A, then:

```bash
ros2 launch phase3_robot slam.launch.py                       # second terminal
ros2 run teleop_twist_keyboard teleop_twist_keyboard          # third: drive around
ros2 run nav2_map_server map_saver_cli -f ~/ros2_ws/src/phase3_robot/config/house_map
cd ~/ros2_ws && colcon build --packages-select phase3_robot   # installs the map
```

**Restart Gazebo before you navigate.** Nav2 expects the robot at the place
where SLAM started.

## 3. Everything together

```bash
ros2 launch phase3_robot full_system.launch.py
```

This is heavy. Useful options:

| Option | Meaning |
|---|---|
| `gui:=false` | No Gazebo window |
| `mode:=nav` | Nav2 with the saved map, instead of SLAM |
| `cpp:=true` | C++ nodes instead of Python |
| `use_pytorch:=false` | Leave a node out (also `yolo`, `tflite`, `onnx`, `llm`, `fusion`) |
| `inference_rate:=0.5` | Images per second for each model |
| `num_threads:=1` | CPU threads for each model |

## 4. Tests

```bash
cd ~/ros2_ws
colcon build --packages-select phase3_robot && source install/setup.bash
colcon test --packages-select phase3_robot
colcon test-result --verbose
```

| Test | Checks |
|---|---|
| `test_ai_utils.py`, `.cpp` | Image scaling, YOLO boxes, LLM replies, fusion |
| `test_robot_config.py` | URDF, EKF, SLAM and Nav2 settings fit together |
| `test_nodes.launch.py` | The real nodes together, with a fake camera and a fake Ollama |

None of them needs Gazebo, AI models or Ollama.

## 5. CI/CD on GitHub

- **CI** (`.github/workflows/ci.yml`): builds and tests every push and pull request.
- **CD** (`.github/workflows/release.yml`): a version tag publishes a Docker image,
  but only if all tests pass.

```bash
git tag v1.1.0 && git push origin v1.1.0
```

## Topics

| Topic | Type | From |
|---|---|---|
| `/camera/image_raw`, `/scan`, `/imu`, `/odom` | sensors | Gazebo |
| `/odometry/filtered` | Odometry | EKF |
| `/yolo/detections`, `/yolo/detections_json` | Detection2DArray (Python only), JSON | YOLO |
| `/pytorch/classification`, `/tflite/classification`, `/onnx/classification` | JSON | classifiers |
| `/llm/command` → `/llm/response` | String → JSON | LLM |
| `/ai/scene_report`, `/ai/recommended_action` | JSON, String | fusion |

## Limits

- `/ai/recommended_action` is only advice: nothing slows the robot down yet.
- The LLM can move, turn and stop. "Go to the kitchen" is understood, but not
  connected to Nav2 yet.
- "stop" skips the LLM and every LLM motion ends after 2 seconds, but this is
  not an emergency stop for a real robot.

## Problems

| Problem | Solution |
|---|---|
| `cv_bridge` fails with `_ARRAY_API not found` | `pip3 install "numpy<2"` |
| Gazebo does not start, or the robot is missing | An old Gazebo still runs: `killall -9 gzserver gzclient` |
| `libdiagnostic_updater.so` not found | `sudo apt install ros-humble-diagnostic-updater` |
| Everything is slow | `gui:=false`, and leave out the nodes you do not need |

## Licence

Apache-2.0, see [LICENSE](LICENSE). YOLOv8 and the `ultralytics` package are
not part of this repository. They have their own licence (AGPL-3.0): check it
before you use them in a commercial or closed product.
