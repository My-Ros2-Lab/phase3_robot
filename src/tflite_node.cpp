/**
 * tflite_node.cpp  —  TensorFlow Lite image classification (C++) for phase3_robot.
 *
 * Requires: the TF Lite C library (scripts/install_cpp_libs.sh tflite). Without
 * it, the node runs in stub mode.
 * Create the model once: python3 scripts/prepare_models.py
 *
 * Subscribes:  /camera/image_raw         (sensor_msgs/Image)
 * Publishes:   /tflite/classification    (std_msgs/String)  JSON top-k
 */
#include "phase3_robot/throttled_image_node.hpp"

#ifdef HAVE_TFLITE
#include "tensorflow/lite/c/c_api.h"
#endif

using phase3_robot::json;

class TfliteNodeCpp : public phase3_robot::ThrottledImageNode
{
public:
  TfliteNodeCpp()
  : ThrottledImageNode("tflite_node_cpp")
  {
    declare_parameter("model_path", "mobilenet_v2.tflite");
    declare_parameter("labels_path", "imagenet_labels.txt");
    declare_parameter("top_k", 3);
    labels_ = get_labels();
    top_k_ = static_cast<int>(get_parameter("top_k").as_int());
    const auto model_path = find_file("model_path");
    const int threads = static_cast<int>(get_parameter("num_threads").as_int());

#ifdef HAVE_TFLITE
    model_ = TfLiteModelCreateFromFile(model_path.c_str());
    if (model_) {
      auto * options = TfLiteInterpreterOptionsCreate();
      TfLiteInterpreterOptionsSetNumThreads(options, threads);
      interp_ = TfLiteInterpreterCreate(model_, options);
      TfLiteInterpreterOptionsDelete(options);
      if (interp_ && TfLiteInterpreterAllocateTensors(interp_) == kTfLiteOk) {
        const auto * input = TfLiteInterpreterGetInputTensor(interp_, 0);
        size_ = TfLiteTensorDim(input, 1);     // [1, H, W, 3]
        model_ok_ = true;
        RCLCPP_INFO(
          get_logger(), "TFLite model loaded: %s input=%dx%d",
          model_path.c_str(), size_, size_);
      }
    }
    if (!model_ok_) {warn_stub("Cannot load model: " + model_path);}
#else
    (void)threads;
    warn_stub("Compiled without TF Lite");
#endif
    start("/tflite/classification");
  }

  ~TfliteNodeCpp() override
  {
#ifdef HAVE_TFLITE
    if (interp_) {TfLiteInterpreterDelete(interp_);}
    if (model_) {TfLiteModelDelete(model_);}
#endif
  }

private:
  json process_image(const cv::Mat & rgb) override
  {
#ifdef HAVE_TFLITE
    if (model_ok_) {
      auto * input = TfLiteInterpreterGetInputTensor(interp_, 0);
      const cv::Mat img = TfLiteTensorType(input) == kTfLiteUInt8 ?
        phase3_robot::center_crop_resize(rgb, size_) :    // quantised: raw pixels
        phase3_robot::preprocess_keras(rgb, size_);       // float: [-1, 1]
      if (TfLiteTensorCopyFromBuffer(input, img.data, img.total() * img.elemSize()) != kTfLiteOk ||
        TfLiteInterpreterInvoke(interp_) != kTfLiteOk)
      {
        throw std::runtime_error("TF Lite inference failed");
      }

      // Use the C-API accessor functions rather than struct fields
      const auto * output = TfLiteInterpreterGetOutputTensor(interp_, 0);
      const int n = TfLiteTensorDim(output, 1);
      std::vector<float> scores(n);
      if (TfLiteTensorType(output) == kTfLiteUInt8) {
        const auto q = TfLiteTensorQuantizationParams(output);
        const auto * d = static_cast<const uint8_t *>(TfLiteTensorData(output));
        for (int i = 0; i < n; ++i) {scores[i] = (d[i] - q.zero_point) * q.scale;}
      } else {
        const auto * d = static_cast<const float *>(TfLiteTensorData(output));
        scores.assign(d, d + n);
      }
      return phase3_robot::top_k(scores, labels_, top_k_);
    }
#endif
    (void)rgb;
    return {{"top", json::array()}, {"note", "stub"}};
  }

  std::vector<std::string> labels_;
  int top_k_{3};
#ifdef HAVE_TFLITE
  TfLiteModel * model_{nullptr};
  TfLiteInterpreter * interp_{nullptr};
  int size_{224};
  bool model_ok_{false};
#endif
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<TfliteNodeCpp>());
  rclcpp::shutdown();
  return 0;
}
