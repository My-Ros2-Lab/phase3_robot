// throttled_image_node.hpp — Base class for all C++ camera AI nodes.
//
// Running a model on every camera frame overloads the CPU. This class keeps
// only the newest image and calls process_image() at most `inference_rate`
// times per second (throttling).
#pragma once

#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <cv_bridge/cv_bridge.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>

#include "phase3_robot/ai_utils.hpp"

namespace phase3_robot
{

class ThrottledImageNode : public rclcpp::Node
{
protected:
  explicit ThrottledImageNode(const std::string & name)
  : Node(name)
  {
    declare_parameter("image_topic", "/camera/image_raw");
    // NOTE: inference_rate is a maximum. If the node cannot reach it, your
    // CPU is too slow for this model: lower the rate.
    declare_parameter("inference_rate", 5.0);
    // NOTE: use the number of physical CPU cores. More is often slower.
    declare_parameter("num_threads", 2);
    // Reliable: large images are lost otherwise, especially on WSL2. Set this
    // to false only if your camera driver publishes as "best effort".
    declare_parameter("reliable", true);
  }

  // Call at the end of the constructor, once the model is loaded
  void start(const std::string & output_topic)
  {
    const double rate = get_parameter("inference_rate").as_double();
    if (rate <= 0.0) {throw std::invalid_argument("inference_rate must be greater than 0");}
    pub_ = create_publisher<std_msgs::msg::String>(output_topic, 10);
    const auto topic = get_parameter("image_topic").as_string();
    rclcpp::QoS qos(1);   // queue of 1: only the newest image matters
    if (!get_parameter("reliable").as_bool()) {qos.best_effort();}
    sub_ = create_subscription<sensor_msgs::msg::Image>(
      topic, qos,
      // Just store, do not process
      [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {latest_ = msg;});
    timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / rate), [this]() {run_inference();});
    RCLCPP_INFO(
      get_logger(), "Ready: %s at up to %g images per second", topic.c_str(), rate);
  }

  // Gets an RGB image, returns the JSON to publish
  virtual json process_image(const cv::Mat & rgb) = 0;

  std::string find_file(const std::string & param)
  {
    return resolve_model_path(
      get_parameter(param).as_string(),
      ament_index_cpp::get_package_share_directory("phase3_robot"));
  }

  std::vector<std::string> get_labels()
  {
    const auto path = find_file("labels_path");
    auto labels = load_labels(path);
    if (labels.empty()) {
      RCLCPP_WARN(
        get_logger(), "Labels not found: %s - class numbers will be shown", path.c_str());
    } else {
      RCLCPP_INFO(get_logger(), "Loaded %zu labels", labels.size());
    }
    return labels;
  }

  // Without a model the node keeps running and publishes empty results
  void warn_stub(const std::string & reason)
  {
    RCLCPP_WARN(get_logger(), "%s - stub mode (empty results)", reason.c_str());
  }

private:
  void run_inference()
  {
    if (!latest_) {return;}
    const auto msg = latest_;
    latest_.reset();   // use each frame once
    try {
      const auto rgb = cv_bridge::toCvShare(msg, "rgb8");
      std_msgs::msg::String out;
      out.data = process_image(rgb->image).dump();
      pub_->publish(out);
    } catch (const std::exception & e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "Inference failed: %s", e.what());
    }
  }

  sensor_msgs::msg::Image::ConstSharedPtr latest_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace phase3_robot
