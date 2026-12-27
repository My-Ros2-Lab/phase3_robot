/**
 * pytorch_node.cpp  —  TorchScript MobileNetV2 classification (C++) for phase3_robot.
 *
 * Requires: LibTorch (scripts/install_cpp_libs.sh torch). Without it, the node
 * runs in stub mode.
 * Create the model once: python3 scripts/prepare_models.py
 *
 * Subscribes:  /camera/image_raw          (sensor_msgs/Image)
 * Publishes:   /pytorch/classification    (std_msgs/String)  JSON top-k
 */
// torch must come first: it defines macros that clash with other headers
#ifdef HAVE_TORCH
#include <ATen/Parallel.h>
#include <torch/script.h>
#endif

#include "phase3_robot/throttled_image_node.hpp"

using phase3_robot::json;

class PytorchNodeCpp : public phase3_robot::ThrottledImageNode
{
public:
  PytorchNodeCpp()
  : ThrottledImageNode("pytorch_node_cpp")
  {
    declare_parameter("model_path", "mobilenet_v2.pt");
    declare_parameter("labels_path", "imagenet_labels.txt");
    declare_parameter("top_k", 3);
    labels_ = get_labels();
    top_k_ = static_cast<int>(get_parameter("top_k").as_int());
    const auto model_path = find_file("model_path");
    const int threads = static_cast<int>(get_parameter("num_threads").as_int());

#ifdef HAVE_TORCH
    try {
      at::set_num_threads(threads);
      module_ = torch::jit::load(model_path, torch::kCPU);
      module_.eval();
      model_ok_ = true;
      RCLCPP_INFO(get_logger(), "TorchScript model loaded: %s", model_path.c_str());
    } catch (const c10::Error &) {
      warn_stub("Cannot load model: " + model_path);
    }
#else
    (void)threads;
    warn_stub("Compiled without LibTorch");
#endif
    start("/pytorch/classification");
  }

private:
  json process_image(const cv::Mat & rgb) override
  {
#ifdef HAVE_TORCH
    if (model_ok_) {
      auto data = phase3_robot::preprocess_imagenet(rgb);
      torch::NoGradGuard no_grad;
      const auto input = torch::from_blob(data.data(), {1, 3, 224, 224});
      const auto probs =
        torch::softmax(module_.forward({input}).toTensor()[0], 0).contiguous();
      const float * p = probs.data_ptr<float>();
      return phase3_robot::top_k({p, p + probs.numel()}, labels_, top_k_);
    }
#endif
    (void)rgb;
    return {{"top", json::array()}, {"note", "stub"}};
  }

  std::vector<std::string> labels_;
  int top_k_{3};
#ifdef HAVE_TORCH
  torch::jit::script::Module module_;
  bool model_ok_{false};
#endif
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PytorchNodeCpp>());
  rclcpp::shutdown();
  return 0;
}
