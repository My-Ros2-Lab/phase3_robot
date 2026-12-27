/**
 * integrated_ai_node.cpp  —  Multi-modal AI fusion node (C++) for phase3_robot.
 *
 * Fuses outputs from the AI nodes and publishes a unified scene report and
 * recommended action at 2 Hz. Old data is ignored.
 *
 * Subscribes:
 *   /yolo/detections_json      (std_msgs/String)
 *   /pytorch/classification    (std_msgs/String)
 *   /tflite/classification     (std_msgs/String)
 *   /onnx/classification       (std_msgs/String)
 *   /llm/response              (std_msgs/String)
 *
 * Publishes:
 *   /ai/scene_report           (std_msgs/String)  fused JSON
 *   /ai/recommended_action     (std_msgs/String)  action string
 *
 * Parameters:
 *   max_age      (double)  ignore vision results older than this (s)  default 3.0
 *   llm_max_age  (double)  ignore LLM actions older than this (s)     default 10.0
 */
#include <chrono>
#include <map>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include "phase3_robot/ai_utils.hpp"

using namespace std::chrono_literals;
using phase3_robot::json;
using Clock = std::chrono::steady_clock;
using StringMsg = std_msgs::msg::String;

class IntegratedAiNodeCpp : public rclcpp::Node
{
public:
  IntegratedAiNodeCpp()
  : Node("integrated_ai_node_cpp")
  {
    declare_parameter("max_age", 3.0);
    declare_parameter("llm_max_age", 10.0);

    for (const auto & [key, topic] : std::map<std::string, std::string>{
        {"yolo", "/yolo/detections_json"}, {"pytorch", "/pytorch/classification"},
        {"tflite", "/tflite/classification"}, {"onnx", "/onnx/classification"},
        {"llm", "/llm/response"}})
    {
      slots_[key];
      subs_.push_back(
        create_subscription<StringMsg>(
          topic, 10, [this, key = key](StringMsg::ConstSharedPtr m) {store(key, m->data);}));
    }

    pub_report_ = create_publisher<StringMsg>("/ai/scene_report", 10);
    pub_action_ = create_publisher<StringMsg>("/ai/recommended_action", 10);
    timer_ = create_wall_timer(500ms, [this]() {fuse();});
    RCLCPP_INFO(get_logger(), "IntegratedAiNodeCpp ready");
  }

private:
  struct Slot
  {
    json data = json::object();
    Clock::time_point stamp;
  };

  void store(const std::string & key, const std::string & text)
  {
    json data = json::parse(text, nullptr, false);
    if (!data.is_object()) {
      RCLCPP_WARN(get_logger(), "%s: not a JSON object, ignored", key.c_str());
      return;
    }
    slots_[key] = {std::move(data), Clock::now()};
  }

  // Latest data, or {} if there is none or it is too old
  json fresh(const std::string & key)
  {
    const double max_age = get_parameter(key == "llm" ? "llm_max_age" : "max_age").as_double();
    const auto & s = slots_[key];
    const double age = std::chrono::duration<double>(Clock::now() - s.stamp).count();
    return age < max_age ? s.data : json::object();
  }

  void fuse()
  {
    std::map<std::string, json> data;
    std::vector<std::string> sources, detections;
    for (const auto & slot : slots_) {
      data[slot.first] = fresh(slot.first);
      if (!data[slot.first].empty()) {sources.push_back(slot.first);}
    }

    const json dets = data["yolo"].value("detections", json::array());
    for (const auto & d : dets) {
      const bool ok = d.is_object() && d.contains("class") && d["class"].is_string();
      detections.push_back(ok ? d["class"].get<std::string>() : "?");
    }
    const std::vector<std::string> labels{
      phase3_robot::top_label(data["pytorch"]), phase3_robot::top_label(data["tflite"]),
      phase3_robot::top_label(data["onnx"])};
    const json & llm = data["llm"];
    const std::string llm_action =
      llm.contains("action") && llm["action"].is_string() ? llm["action"].get<std::string>() : "";
    const std::string action = phase3_robot::recommend_action(detections, llm_action);

    const json report = {
      {"timestamp", std::chrono::duration<double>(
          std::chrono::system_clock::now().time_since_epoch()).count()},
      {"fresh_sources", sources},
      {"yolo_detections", detections},
      {"pytorch_label", labels[0]},
      {"tflite_label", labels[1]},
      {"onnx_label", labels[2]},
      {"voted_scene_label", phase3_robot::vote(labels)},
      {"llm_action", llm_action},
      {"recommended_action", action}};

    StringMsg report_msg, action_msg;
    report_msg.data = report.dump();
    action_msg.data = action;
    pub_report_->publish(report_msg);
    pub_action_->publish(action_msg);
  }

  std::map<std::string, Slot> slots_;
  std::vector<rclcpp::Subscription<StringMsg>::SharedPtr> subs_;
  rclcpp::Publisher<StringMsg>::SharedPtr pub_report_, pub_action_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<IntegratedAiNodeCpp>());
  rclcpp::shutdown();
  return 0;
}
