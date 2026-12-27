/**
 * yolo_node.cpp  —  YOLOv8 ONNX object detection (C++) for phase3_robot.
 *
 * Requires: ONNX Runtime (scripts/install_cpp_libs.sh onnx). Without it, the node
 * runs in stub mode.
 * Works with any export size (320, 640, ...): it is read from the model.
 * Create the model once: python3 scripts/prepare_models.py
 *
 * Subscribes:  /camera/image_raw        (sensor_msgs/Image)
 * Publishes:   /yolo/detections_json    (std_msgs/String)   JSON
 */
#include "phase3_robot/throttled_image_node.hpp"

#ifdef HAVE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

using phase3_robot::json;

class YoloNodeCpp : public phase3_robot::ThrottledImageNode
{
public:
  YoloNodeCpp()
  : ThrottledImageNode("yolo_node_cpp")
  {
    declare_parameter("model_path", "yolov8n.onnx");
    declare_parameter("confidence", 0.5);
    conf_ = static_cast<float>(get_parameter("confidence").as_double());
    const auto model_path = find_file("model_path");
    const int threads = static_cast<int>(get_parameter("num_threads").as_int());

#ifdef HAVE_ONNXRUNTIME
    try {
      Ort::SessionOptions so;
      so.SetIntraOpNumThreads(threads);
      so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
      session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), so);
      Ort::AllocatorWithDefaultOptions alloc;
      input_name_  = session_->GetInputNameAllocated(0, alloc).get();
      output_name_ = session_->GetOutputNameAllocated(0, alloc).get();
      // Input is [1, 3, H, W]
      const auto shape =
        session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
      if (shape.size() == 4 && shape[2] > 0 && shape[3] > 0) {
        net_h_ = static_cast<int>(shape[2]);
        net_w_ = static_cast<int>(shape[3]);
      }
      RCLCPP_INFO(get_logger(), "ONNX model loaded: %s", model_path.c_str());
    } catch (const Ort::Exception & e) {
      session_.reset();
      warn_stub(std::string("Cannot load model: ") + e.what());
    }
#else
    (void)threads;
    warn_stub("Compiled without ONNX Runtime");
#endif
    start("/yolo/detections_json");
  }

private:
  json process_image(const cv::Mat & rgb) override
  {
#ifdef HAVE_ONNXRUNTIME
    if (session_) {
      const auto lb = phase3_robot::letterbox(rgb, net_w_, net_h_);
      auto data = phase3_robot::to_chw(lb.image);
      const std::array<int64_t, 4> shape{1, 3, net_h_, net_w_};
      auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      auto input = Ort::Value::CreateTensor<float>(
        mem, data.data(), data.size(), shape.data(), shape.size());
      const char * in[]  = {input_name_.c_str()};
      const char * out[] = {output_name_.c_str()};
      auto result = session_->Run(Ort::RunOptions{nullptr}, in, &input, 1, out, 1);
      const auto out_shape = result[0].GetTensorTypeAndShapeInfo().GetShape();
      if (out_shape.size() != 3 || out_shape[1] != 84) {
        throw std::runtime_error("not a YOLOv8 COCO model (expected output [1, 84, N])");
      }
      return phase3_robot::decode_yolov8(
        result[0].GetTensorData<float>(), out_shape[2], conf_, lb, rgb.cols, rgb.rows);
    }
#endif
    (void)rgb;
    return {{"detections", json::array()}, {"note", "stub"}};
  }

  float conf_{0.5f};
#ifdef HAVE_ONNXRUNTIME
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "yolo_node_cpp"};
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_, output_name_;
  int net_w_{640}, net_h_{640};
#endif
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<YoloNodeCpp>());
  rclcpp::shutdown();
  return 0;
}
