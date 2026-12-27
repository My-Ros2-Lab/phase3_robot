cmake_minimum_required(VERSION 3.16)
project(phase3_robot)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Installed nodes remember where libtorch and the other libraries are
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

# ── Core packages ────────────────────────────────────────────────────────────
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc dnn)
find_package(nlohmann_json REQUIRED)
find_package(CURL REQUIRED)

# ── Optional AI libraries ────────────────────────────────────────────────────
# A node whose library is missing is still built, in stub mode (empty results).
# The build output says "found" or "NOT found" for each one.
# scripts/install_cpp_libs.sh installs them in the home folder.

# LibTorch: ~/libtorch, or pass -DTorch_DIR=...
find_package(Torch QUIET PATHS $ENV{HOME}/libtorch)

# ONNX Runtime: ~/onnxruntime or /usr/local
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  PATHS $ENV{HOME}/onnxruntime/include
  PATH_SUFFIXES onnxruntime onnxruntime/core/session)
find_library(ONNXRUNTIME_LIB onnxruntime PATHS $ENV{HOME}/onnxruntime/lib)

# TF Lite C library: ~/tensorflow_src (headers) and ~/tflite_build
find_path(TFLITE_INCLUDE_DIR tensorflow/lite/c/c_api.h
  PATHS $ENV{HOME}/tensorflow_src)
find_library(TFLITE_LIB tensorflowlite_c
  PATHS $ENV{HOME}/tflite_build)

# ── C++ executables ──────────────────────────────────────────────────────────
set(NODES yolo pytorch tflite onnx llm integrated_ai)
foreach(name ${NODES})
  set(tgt ${name}_node_cpp)
  add_executable(${tgt} src/${name}_node.cpp)
  target_include_directories(${tgt} PRIVATE include)
  ament_target_dependencies(${tgt}
    ament_index_cpp rclcpp std_msgs sensor_msgs geometry_msgs cv_bridge)
  target_link_libraries(${tgt} ${OpenCV_LIBS} nlohmann_json::nlohmann_json)
  list(APPEND TARGETS ${tgt})
endforeach()
target_link_libraries(llm_node_cpp CURL::libcurl)

if(Torch_FOUND)
  target_link_libraries(pytorch_node_cpp ${TORCH_LIBRARIES})
  target_compile_definitions(pytorch_node_cpp PRIVATE HAVE_TORCH)
  message(STATUS "phase3_robot: LibTorch found")
else()
  message(STATUS "phase3_robot: LibTorch NOT found - pytorch_node_cpp in stub mode")
endif()

if(ONNXRUNTIME_LIB AND ONNXRUNTIME_INCLUDE_DIR)
  foreach(tgt yolo_node_cpp onnx_node_cpp)
    target_include_directories(${tgt} PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(${tgt} ${ONNXRUNTIME_LIB})
    target_compile_definitions(${tgt} PRIVATE HAVE_ONNXRUNTIME)
  endforeach()
  message(STATUS "phase3_robot: ONNX Runtime found")
else()
  message(STATUS "phase3_robot: ONNX Runtime NOT found - yolo/onnx C++ nodes in stub mode")
endif()

if(TFLITE_LIB AND TFLITE_INCLUDE_DIR)
  target_include_directories(tflite_node_cpp PRIVATE ${TFLITE_INCLUDE_DIR})
  target_link_libraries(tflite_node_cpp ${TFLITE_LIB})
  target_compile_definitions(tflite_node_cpp PRIVATE HAVE_TFLITE)
  message(STATUS "phase3_robot: TF Lite found")
else()
  message(STATUS "phase3_robot: TF Lite NOT found - tflite_node_cpp in stub mode")
endif()

install(TARGETS ${TARGETS} DESTINATION lib/${PROJECT_NAME})

# ── Python nodes ─────────────────────────────────────────────────────────────
ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS
  phase3_robot/yolo_node.py
  phase3_robot/pytorch_node.py
  phase3_robot/tflite_node.py
  phase3_robot/onnx_node.py
  phase3_robot/llm_node.py
  phase3_robot/integrated_ai_node.py
  DESTINATION lib/${PROJECT_NAME})

# ── Data directories ─────────────────────────────────────────────────────────
install(DIRECTORY urdf worlds config launch models
  DESTINATION share/${PROJECT_NAME})

# ── Tests: colcon test --packages-select phase3_robot ────────────────────────
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)
  find_package(launch_testing_ament_cmake REQUIRED)

  # C++ unit tests
  ament_add_gtest(test_ai_utils_cpp test/test_ai_utils.cpp)
  target_include_directories(test_ai_utils_cpp PRIVATE include)
  target_link_libraries(test_ai_utils_cpp ${OpenCV_LIBS} nlohmann_json::nlohmann_json)

  # Python unit tests
  ament_add_pytest_test(test_ai_utils_py test/test_ai_utils.py)
  ament_add_pytest_test(test_robot_config test/test_robot_config.py)

  # Integration test: starts the real nodes, without Gazebo or AI models
  add_launch_test(test/test_nodes.launch.py TIMEOUT 400)
endif()

ament_package()
