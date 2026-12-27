# phase3_robot in a container, without a screen (gui:=false).
#
#   docker build -t phase3_robot .
#   docker run --rm -it phase3_robot
#
# Models are not included. Mount your folder and start the AI nodes with:
#   docker run --rm -it --network host \
#     -v ~/ros2_ws/src/phase3_robot/models:/ws/install/phase3_robot/share/phase3_robot/models \
#     phase3_robot ros2 launch phase3_robot full_system.launch.py gui:=false use_yolo:=false
FROM ros:humble

RUN apt-get update && apt-get install -y python3-pip && rm -rf /var/lib/apt/lists/*

# Small AI runtimes. PyTorch and ultralytics (several GB) are left out.
RUN pip3 install --no-cache-dir "numpy<2" onnxruntime tflite-runtime

WORKDIR /ws

# Dependencies first, so that a code change does not install them again
COPY package.xml src/phase3_robot/package.xml
RUN apt-get update && rosdep update --rosdistro humble \
  && rosdep install --from-paths src --ignore-src -y --rosdistro humble \
  && rm -rf /var/lib/apt/lists/*

COPY . src/phase3_robot
RUN . /opt/ros/humble/setup.sh && colcon build --cmake-args -DBUILD_TESTING=OFF

RUN printf '#!/bin/bash\nsource /opt/ros/humble/setup.bash\nsource /ws/install/setup.bash\nexec "$@"\n' \
  > /entrypoint.sh && chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["ros2", "launch", "phase3_robot", "gazebo.launch.py", "gui:=false"]
