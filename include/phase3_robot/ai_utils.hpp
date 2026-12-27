// ai_utils.hpp — Shared logic for the C++ AI nodes. No ROS nodes in here, so
// it can be unit-tested on its own (see test/test_ai_utils.cpp).
//
// The Python nodes use the same rules: phase3_robot/ai_utils.py
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace phase3_robot
{
using json = nlohmann::json;

// ── Files ────────────────────────────────────────────────────────────────────

// 1. The path as given.  2. The package's installed models/ folder.
inline std::string resolve_model_path(
  const std::string & name, const std::string & share_dir)
{
  namespace fs = std::filesystem;
  if (fs::is_regular_file(name)) {return fs::absolute(name).string();}
  const fs::path in_share = fs::path(share_dir) / "models" / name;
  return fs::is_regular_file(in_share) ? in_share.string() : name;
}

inline std::vector<std::string> load_labels(const std::string & path)
{
  std::vector<std::string> labels;
  std::ifstream f(path);
  for (std::string line; std::getline(f, line); ) {
    if (!line.empty() && line.back() == '\r') {line.pop_back();}
    if (!line.empty()) {labels.push_back(line);}
  }
  return labels;
}

// ── Image pre-processing ─────────────────────────────────────────────────────

// Cut out the centre square and resize it, without squashing the image.
// Same result as the standard "resize short side to 256, crop 224".
inline cv::Mat center_crop_resize(const cv::Mat & img, int size = 224)
{
  const int side = std::max(
    1, static_cast<int>(std::lround(std::min(img.rows, img.cols) * 224.0 / 256.0)));
  const cv::Rect roi((img.cols - side) / 2, (img.rows - side) / 2, side, side);
  cv::Mat out;
  cv::resize(
    img(roi), out, cv::Size(size, size), 0, 0,
    side > size ? cv::INTER_AREA : cv::INTER_LINEAR);
  return out;
}

// float HWC image -> flat CHW buffer
inline std::vector<float> to_chw(const cv::Mat & fp)
{
  const size_t plane = static_cast<size_t>(fp.rows) * fp.cols;
  std::vector<float> data(3 * plane);
  for (int y = 0; y < fp.rows; ++y) {
    const auto * row = fp.ptr<cv::Vec3f>(y);
    for (int x = 0; x < fp.cols; ++x) {
      for (size_t c = 0; c < 3; ++c) {
        data[c * plane + static_cast<size_t>(y) * fp.cols + x] = row[x][static_cast<int>(c)];
      }
    }
  }
  return data;
}

// RGB image -> [1, 3, H, W] with ImageNet mean/std (PyTorch, ONNX)
inline std::vector<float> preprocess_imagenet(const cv::Mat & rgb, int size = 224)
{
  cv::Mat fp;
  center_crop_resize(rgb, size).convertTo(fp, CV_32F, 1.0 / 255.0);
  cv::subtract(fp, cv::Scalar(0.485, 0.456, 0.406), fp);
  cv::divide(fp, cv::Scalar(0.229, 0.224, 0.225), fp);
  return to_chw(fp);
}

// RGB image -> [H, W, 3] floats in [-1, 1] for the Keras MobileNetV2 model.
// Keras MobileNetV2 does NOT use the ImageNet mean/std of PyTorch.
inline cv::Mat preprocess_keras(const cv::Mat & rgb, int size = 224)
{
  cv::Mat fp;
  center_crop_resize(rgb, size).convertTo(fp, CV_32F, 1.0 / 127.5, -1.0);
  return fp;
}

// ── Classification results ───────────────────────────────────────────────────

inline std::vector<float> softmax(const std::vector<float> & x)
{
  const float mx = *std::max_element(x.begin(), x.end());
  std::vector<float> out(x.size());
  std::transform(x.begin(), x.end(), out.begin(), [mx](float v) {return std::exp(v - mx);});
  const float sum = std::accumulate(out.begin(), out.end(), 0.0f);
  for (auto & v : out) {v /= sum;}
  return out;
}

// {"top": [{"label": ..., "score": ...}, ...]}, best first
inline json top_k(
  const std::vector<float> & probs, const std::vector<std::string> & labels, int k)
{
  // Models from TF Hub have 1001 outputs (index 0 = background)
  const int offset = (probs.size() == 1001 && labels.size() == 1000) ? 1 : 0;
  k = std::clamp(k, 0, static_cast<int>(probs.size()));
  std::vector<int> idx(probs.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(
    idx.begin(), idx.begin() + k, idx.end(),
    [&probs](int a, int b) {return probs[a] > probs[b];});

  json top = json::array();
  for (int i = 0; i < k; ++i) {
    const int li = idx[i] - offset;
    const bool ok = li >= 0 && li < static_cast<int>(labels.size());
    top.push_back(
      {{"label", ok ? labels[li] : std::to_string(idx[i])},
        {"score", std::round(probs[idx[i]] * 1e4) / 1e4}});
  }
  return {{"top", top}};
}

// ── YOLO ─────────────────────────────────────────────────────────────────────

// The 80 COCO classes, in the order YOLOv8 uses
inline const std::array<const char *, 80> COCO_NAMES = {
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
  "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
  "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
  "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
  "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
  "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
  "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
  "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
  "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"};

struct Letterbox
{
  cv::Mat image;     // float RGB in [0, 1], network size
  float scale{1.f};  // network pixels per original pixel
  int pad_x{0}, pad_y{0};
};

// Resize without squashing and fill the border with grey, like Ultralytics
inline Letterbox letterbox(const cv::Mat & rgb, int net_w, int net_h)
{
  Letterbox lb;
  lb.scale = std::min(
    static_cast<float>(net_w) / rgb.cols, static_cast<float>(net_h) / rgb.rows);
  const int w = std::min(net_w, static_cast<int>(std::lround(rgb.cols * lb.scale)));
  const int h = std::min(net_h, static_cast<int>(std::lround(rgb.rows * lb.scale)));
  lb.pad_x = (net_w - w) / 2;
  lb.pad_y = (net_h - h) / 2;
  cv::Mat canvas(net_h, net_w, CV_8UC3, cv::Scalar(114, 114, 114)), resized;
  cv::resize(rgb, resized, cv::Size(w, h));
  resized.copyTo(canvas(cv::Rect(lb.pad_x, lb.pad_y, w, h)));
  canvas.convertTo(lb.image, CV_32F, 1.0 / 255.0);
  return lb;
}

// YOLOv8 output [84, anchors]: rows 0-3 are cx, cy, w, h, rows 4-83 are class
// scores. One object gives many overlapping boxes; NMS keeps the best one.
inline json decode_yolov8(
  const float * data, int64_t anchors, float conf_thresh,
  const Letterbox & lb, int orig_w, int orig_h, float iou_thresh = 0.45f)
{
  std::vector<cv::Rect2d> boxes;
  std::vector<float> scores;
  std::vector<int> classes;
  for (int64_t a = 0; a < anchors; ++a) {
    int cls = 0;
    float best = 0.f;
    for (int c = 0; c < 80; ++c) {
      const float s = data[(4 + c) * anchors + a];
      if (s > best) {best = s; cls = c;}
    }
    if (best < conf_thresh) {continue;}
    const float w = data[2 * anchors + a] / lb.scale;
    const float h = data[3 * anchors + a] / lb.scale;
    const float cx = (data[0 * anchors + a] - lb.pad_x) / lb.scale;
    const float cy = (data[1 * anchors + a] - lb.pad_y) / lb.scale;
    boxes.emplace_back(cx - w / 2, cy - h / 2, w, h);
    scores.push_back(best);
    classes.push_back(cls);
  }

  // Shift each class to its own area, so NMS never removes a different class.
  // (NMSBoxesBatched does the same, but Ubuntu 22.04's OpenCV 4.5 lacks it.)
  std::vector<cv::Rect2d> shifted = boxes;
  for (size_t i = 0; i < shifted.size(); ++i) {shifted[i].x += classes[i] * 1e5;}
  std::vector<int> keep;
  cv::dnn::NMSBoxes(shifted, scores, conf_thresh, iou_thresh, keep);

  const auto r1 = [](double v) {return std::round(v * 10.0) / 10.0;};
  json dets = json::array();
  for (int i : keep) {
    const auto & b = boxes[i];
    dets.push_back(
      {{"class", COCO_NAMES[classes[i]]},
        {"confidence", std::round(scores[i] * 1e3) / 1e3},
        {"box", {r1(std::clamp(b.x, 0.0, static_cast<double>(orig_w))),
            r1(std::clamp(b.y, 0.0, static_cast<double>(orig_h))),
            r1(std::clamp(b.x + b.width, 0.0, static_cast<double>(orig_w))),
            r1(std::clamp(b.y + b.height, 0.0, static_cast<double>(orig_h)))}}});
  }
  return {{"detections", dets}};
}

// ── LLM commands ─────────────────────────────────────────────────────────────

inline std::string clean(std::string s)
{
  const auto not_space = [](unsigned char c) {return !std::isspace(c);};
  s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
  s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {return std::tolower(c);});
  return s;
}

// True for plain stop commands, which must not wait for the LLM
inline bool is_stop_command(std::string text)
{
  text = clean(text);
  while (!text.empty() && (text.back() == '.' || text.back() == '!')) {text.pop_back();}
  text = clean(text);
  for (const char * w : {"stop", "halt", "freeze", "stop now", "emergency stop"}) {
    if (text == w) {return true;}
  }
  return false;
}

struct Action
{
  std::string action{"stop"}, target, speed{"normal"};
  json to_json() const {return {{"action", action}, {"target", target}, {"speed", speed}};}
};

// Turn the LLM's reply into an Action. Anything unclear becomes a stop.
inline Action parse_llm_action(const std::string & text)
{
  const auto start = text.find('{'), end = text.rfind('}');
  if (start == std::string::npos || end == std::string::npos || end <= start) {return {};}
  const json d = json::parse(text.substr(start, end - start + 1), nullptr, false);
  if (!d.is_object() || !d.contains("action") || !d["action"].is_string()) {return {};}
  const auto text_of = [&d](const char * key, const std::string & fallback) {
      return d.contains(key) && d[key].is_string() && !d[key].get<std::string>().empty() ?
             clean(d[key].get<std::string>()) : fallback;
    };
  return {clean(d["action"].get<std::string>()), text_of("target", ""),
    text_of("speed", "normal")};
}

// Map an action to (linear.x, angular.z). Empty for go_to / look.
// In ROS, a positive angular.z turns LEFT.
inline std::optional<std::pair<double, double>> action_to_velocity(const Action & a)
{
  const auto has = [&a](const char * w) {return a.target.find(w) != std::string::npos;};
  const double speed = a.speed == "slow" ? 0.1 : a.speed == "fast" ? 0.4 : 0.2;
  if (a.action == "move") {
    return std::make_pair(has("back") || has("reverse") ? -speed : speed, 0.0);
  }
  if (a.action == "turn") {
    // No clear direction: do not guess
    return std::make_pair(0.0, has("left") ? 0.5 : has("right") ? -0.5 : 0.0);
  }
  if (a.action == "go_to" || a.action == "look") {return std::nullopt;}
  return std::make_pair(0.0, 0.0);
}

// ── Fusion ───────────────────────────────────────────────────────────────────

inline std::string top_label(const json & data)
{
  if (!data.is_object() || !data.contains("top") || !data["top"].is_array() ||
    data["top"].empty() || !data["top"][0].is_object()) {return "unknown";}
  return data["top"][0].value("label", "unknown");
}

// Majority vote. "unknown" never wins against a real label; first one wins a tie.
inline std::string vote(const std::vector<std::string> & labels)
{
  std::string best = "unknown";
  long best_n = 0;
  for (const auto & l : labels) {
    const long n = std::count(labels.begin(), labels.end(), l);
    if (l != "unknown" && n > best_n) {best = l; best_n = n;}
  }
  return best;
}

inline std::string recommend_action(
  const std::vector<std::string> & detections, const std::string & llm_action)
{
  for (const auto & d : detections) {
    for (const char * s : {"person", "cat", "dog", "chair", "couch", "bed"}) {
      if (clean(d) == s) {return "slow_down";}
    }
  }
  return llm_action.empty() || llm_action == "unknown" ? "continue" : llm_action;
}

}  // namespace phase3_robot
