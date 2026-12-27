/**
 * onnx_node.cpp  —  ONNX Runtime ResNet-18 classification (C++) for phase3_robot.
 *
 * Requires: ONNX Runtime (scripts/install_cpp_libs.sh onnx). Without it, the node
 * runs in stub mode.
 * Create the model once: python3 scripts/prepare_models.py
 *
 * Subscribes:  /camera/image_raw        (sensor_msgs/Image)
 * Publishes:   /onnx/classification     (std_msgs/String)  JSON top-k
 */
#include "phase3_robot/throttled_image_node.hpp"

#ifdef HAVE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

using phase3_robot::json;

class OnnxNodeCpp : public phase3_robot::ThrottledImageNode
{
public:
  OnnxNodeCpp()
  : ThrottledImageNode("onnx_node_cpp")
  {
    declare_parameter("model_path", "resnet18.onnx");
    declare_parameter("labels_path", "imagenet_labels.txt");
    declare_parameter("top_k", 3);
    labels_ = get_labels();
    top_k_ = static_cast<int>(get_parameter("top_k").as_int());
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
      RCLCPP_INFO(get_logger(), "ONNX model loaded: %s", model_path.c_str());
    } catch (const Ort::Exception & e) {
      session_.reset();
      warn_stub(std::string("Cannot load model: ") + e.what());
    }
#else
    (void)threads;
    warn_stub("Compiled without ONNX Runtime");
#endif
    start("/onnx/classification");
  }

private:
  json process_image(const cv::Mat & rgb) override
  {
#ifdef HAVE_ONNXRUNTIME
    if (session_) {
      auto data = phase3_robot::preprocess_imagenet(rgb);
      const std::array<int64_t, 4> shape{1, 3, 224, 224};
      auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      auto input = Ort::Value::CreateTensor<float>(
        mem, data.data(), data.size(), shape.data(), shape.size());
      const char * in[]  = {input_name_.c_str()};
      const char * out[] = {output_name_.c_str()};
      auto result = session_->Run(Ort::RunOptions{nullptr}, in, &input, 1, out, 1);
      const float * scores = result[0].GetTensorData<float>();
      const size_t n = result[0].GetTensorTypeAndShapeInfo().GetElementCount();
      // ResNet outputs raw scores, softmax turns them into probabilities
      return phase3_robot::top_k(
        phase3_robot::softmax({scores, scores + n}), labels_, top_k_);
    }
#endif
    (void)rgb;
    return {{"top", json::array()}, {"note", "stub"}};
  }

  std::vector<std::string> labels_;
  int top_k_{3};
#ifdef HAVE_ONNXRUNTIME
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "onnx_node_cpp"};
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_, output_name_;
#endif
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<OnnxNodeCpp>());
  rclcpp::shutdown();
  return 0;
}
