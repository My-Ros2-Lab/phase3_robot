// Unit tests for include/phase3_robot/ai_utils.hpp (no ROS needed).
// Same rules as test_ai_utils.py, so Python and C++ behave alike.
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "phase3_robot/ai_utils.hpp"

namespace p3 = phase3_robot;
using p3::json;

TEST(Preprocess, KerasUsesMinusOneToOne)
{
  cv::Mat black(64, 48, CV_8UC3, cv::Scalar::all(0)), white(64, 48, CV_8UC3, cv::Scalar::all(255));
  EXPECT_FLOAT_EQ(p3::preprocess_keras(black).at<cv::Vec3f>(0, 0)[0], -1.0f);
  EXPECT_NEAR(p3::preprocess_keras(white).at<cv::Vec3f>(0, 0)[0], 1.0f, 1e-5);
}

TEST(Preprocess, ImagenetIsChannelsFirstRgb)
{
  cv::Mat red(480, 640, CV_8UC3, cv::Scalar(255, 0, 0));
  const auto d = p3::preprocess_imagenet(red);
  ASSERT_EQ(d.size(), 3u * 224 * 224);
  EXPECT_NEAR(d[0], (1.0 - 0.485) / 0.229, 1e-4);
  EXPECT_NEAR(d[224 * 224], (0.0 - 0.456) / 0.224, 1e-4);
}

TEST(Classification, SoftmaxAndTopK)
{
  const auto probs = p3::softmax({1.f, 3.f, 2.f});
  EXPECT_NEAR(probs[0] + probs[1] + probs[2], 1.0, 1e-5);
  const auto r = p3::top_k(probs, {"a", "b", "c"}, 2);
  ASSERT_EQ(r["top"].size(), 2u);
  EXPECT_EQ(r["top"][0]["label"], "b");
  EXPECT_EQ(r["top"][1]["label"], "c");
  EXPECT_EQ(p3::top_k({0.1f, 0.9f}, {}, 5)["top"][0]["label"], "1");
}

// ── YOLO ─────────────────────────────────────────────────────────────────────

struct Box {float cx, cy, w, h, score; int cls;};

static std::vector<float> fake_yolo(const std::vector<Box> & boxes)
{
  const size_t n = boxes.size();
  std::vector<float> d(84 * n, 0.f);
  for (size_t a = 0; a < n; ++a) {
    const auto & b = boxes[a];
    d[a] = b.cx; d[n + a] = b.cy; d[2 * n + a] = b.w; d[3 * n + a] = b.h;
    d[(4 + b.cls) * n + a] = b.score;
  }
  return d;
}

TEST(Yolo, OverlappingBoxesBecomeOneDetectionWithAName)
{
  const auto lb = p3::letterbox(cv::Mat(320, 320, CV_8UC3, cv::Scalar::all(0)), 320, 320);
  const auto d = fake_yolo({
    {100, 100, 50, 50, 0.9f, 0}, {102, 101, 50, 50, 0.8f, 0},   // same person twice
    {100, 100, 50, 50, 0.7f, 16},                               // dog at the same place
    {200, 200, 50, 50, 0.2f, 5}});                              // below the threshold
  const auto r = p3::decode_yolov8(d.data(), 4, 0.5f, lb, 320, 320)["detections"];
  ASSERT_EQ(r.size(), 2u);
  EXPECT_EQ(r[0]["class"], "person");
  EXPECT_EQ(r[1]["class"], "dog");
}

TEST(Yolo, BoxesAreScaledBackToTheCameraImage)
{
  // 640x480 into 320x320: scale 0.5, 40 pixels of padding above and below
  const auto lb = p3::letterbox(cv::Mat(480, 640, CV_8UC3, cv::Scalar::all(0)), 320, 320);
  EXPECT_FLOAT_EQ(lb.scale, 0.5f);
  EXPECT_EQ(lb.pad_y, 40);
  const auto d = fake_yolo({{160, 160, 100, 50, 0.9f, 0}});     // network centre
  const auto box = p3::decode_yolov8(d.data(), 1, 0.5f, lb, 640, 480)["detections"][0]["box"];
  EXPECT_EQ(box, json({220.0, 190.0, 420.0, 290.0}));
}

// ── LLM ──────────────────────────────────────────────────────────────────────

TEST(Llm, StopDoesNotWait)
{
  for (const char * t : {"stop", "STOP!", " Stop. ", "emergency stop"}) {
    EXPECT_TRUE(p3::is_stop_command(t)) << t;
  }
  for (const char * t : {"do not stop", "stop at the door", "turn left", ""}) {
    EXPECT_FALSE(p3::is_stop_command(t)) << t;
  }
}

TEST(Llm, ReplyToVelocity)
{
  const auto vel = [](const char * t) {
      return p3::action_to_velocity(p3::parse_llm_action(t)).value();
    };
  using V = std::pair<double, double>;
  EXPECT_EQ(vel(R"({"action":"move","target":"forward","speed":"slow"})"), V(0.1, 0.0));
  EXPECT_EQ(vel(R"({"action":"move","target":"backward"})"), V(-0.2, 0.0));
  EXPECT_EQ(vel(R"(Sure! {"action":"Turn","target":"LEFT"} Done.)"), V(0.0, 0.5));
  EXPECT_EQ(vel(R"({"action":"turn","target":"right"})"), V(0.0, -0.5));
  // Everything that cannot be understood must stop the robot
  for (const char * t : {"I will move", R"({"action": 5})", R"({"action":"dance"})",
      "{broken}", "} {", R"({"action":"turn","target":null})"})
  {
    EXPECT_EQ(vel(t), V(0.0, 0.0)) << t;
  }
  EXPECT_FALSE(p3::action_to_velocity(p3::parse_llm_action(R"({"action":"go_to"})")));
}

// ── Fusion ───────────────────────────────────────────────────────────────────

TEST(Fusion, VoteAndRecommend)
{
  EXPECT_EQ(p3::vote({"cat", "dog", "dog"}), "dog");
  EXPECT_EQ(p3::vote({"cat", "unknown", "unknown"}), "cat");
  EXPECT_EQ(p3::vote({"cat", "dog", "bus"}), "cat");
  EXPECT_EQ(p3::vote({"unknown", "unknown"}), "unknown");
  EXPECT_EQ(p3::recommend_action({"Person"}, "move"), "slow_down");
  EXPECT_EQ(p3::recommend_action({"car"}, "move"), "move");
  EXPECT_EQ(p3::recommend_action({}, "stop"), "stop");
  EXPECT_EQ(p3::recommend_action({}, ""), "continue");
  EXPECT_EQ(p3::top_label(json::parse(R"({"top":[],"note":"stub"})")), "unknown");
}
