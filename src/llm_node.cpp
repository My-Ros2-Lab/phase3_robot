/**
 * llm_node.cpp  —  Ollama LLM command-parser node (C++) for phase3_robot.
 *
 * Subscribes:  /llm/command      (std_msgs/String)  free-text command
 * Publishes:   /llm/response     (std_msgs/String)  JSON { action, target, speed }
 *              /cmd_vel          (geometry_msgs/Twist)  for move / turn / stop
 *
 * Parameters:
 *   ollama_url     (string)  default "http://localhost:11434"
 *   model_name     (string)  default "mistral"
 *   max_tokens     (int)     default 128
 *   timeout        (double)  default 120.0  seconds to wait for the LLM
 *   move_duration  (double)  default 2.0    stop by itself after this many seconds
 *
 * SAFETY: "stop" acts immediately and does not wait for the LLM. Every move or
 * turn also ends by itself after move_duration. This is still not a
 * replacement for a real emergency stop.
 *
 * go_to / look are only published on /llm/response. They are not connected to
 * Nav2 yet.
 */
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include <curl/curl.h>

#include <geometry_msgs/msg/twist.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include "phase3_robot/ai_utils.hpp"

using namespace std::chrono_literals;
using phase3_robot::Action;
using phase3_robot::json;
using Clock = std::chrono::steady_clock;

static const char * SYSTEM_PROMPT =
  "You are a robot command parser. "
  "Given a natural-language command, reply ONLY with a JSON object:\n"
  "{\"action\":\"<move|stop|turn|go_to|look>\","
  "\"target\":\"<forward|backward|left|right|location>\","
  "\"speed\":\"<slow|normal|fast>\"}\n"
  "No prose, no explanation, just the JSON.";

class LlmNodeCpp : public rclcpp::Node
{
public:
  LlmNodeCpp()
  : Node("llm_node_cpp")
  {
    declare_parameter("ollama_url", "http://localhost:11434");
    declare_parameter("model_name", "mistral");
    declare_parameter("max_tokens", 128);
    // NOTE: slow CPUs need long, especially while the model loads
    declare_parameter("timeout", 120.0);
    declare_parameter("move_duration", 2.0);

    url_           = get_parameter("ollama_url").as_string() + "/api/generate";
    model_name_    = get_parameter("model_name").as_string();
    max_tokens_    = get_parameter("max_tokens").as_int();
    timeout_       = get_parameter("timeout").as_double();
    move_duration_ = get_parameter("move_duration").as_double();

    curl_global_init(CURL_GLOBAL_DEFAULT);

    pub_res_ = create_publisher<std_msgs::msg::String>("/llm/response", 10);
    pub_vel_ = create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
    sub_ = create_subscription<std_msgs::msg::String>(
      "/llm/command", 10,
      [this](std_msgs::msg::String::ConstSharedPtr m) {command_cb(m->data);});
    timer_ = create_wall_timer(50ms, [this]() {auto_stop();});

    // One worker thread talks to Ollama, so the ROS callbacks never block
    worker_ = std::thread([this]() {work();});
    RCLCPP_INFO(get_logger(), "LlmNodeCpp ready | Model: %s", model_name_.c_str());
  }

  ~LlmNodeCpp() override
  {
    {
      std::lock_guard<std::mutex> lk(mu_);
      quit_ = true;
    }
    cv_.notify_all();
    worker_.join();
    curl_global_cleanup();
  }

private:
  void command_cb(const std::string & text)
  {
    RCLCPP_INFO(get_logger(), "Command: %s", text.c_str());
    int number;
    {
      std::lock_guard<std::mutex> lk(mu_);
      number = ++latest_;      // replies to older commands are now ignored
      pending_.reset();
      if (!phase3_robot::is_stop_command(text)) {
        pending_ = text;
        cv_.notify_all();
        return;
      }
    }
    execute(Action{}, number);   // stop now, without asking the LLM
  }

  void work()
  {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
      cv_.wait(lk, [this]() {return quit_ || pending_.has_value();});
      if (quit_) {return;}
      const std::string text = *pending_;
      const int number = latest_;
      pending_.reset();
      lk.unlock();
      const Action action = ask_ollama(text, number);
      execute(action, number);
      lk.lock();
    }
  }

  // Cancels the request when the node closes or a newer command arrives
  struct Request {const LlmNodeCpp * node; int number;};
  static int progress(void * p, curl_off_t, curl_off_t, curl_off_t, curl_off_t)
  {
    const auto * r = static_cast<Request *>(p);
    return r->node->quit_ || r->node->latest_ != r->number;
  }

  static size_t write(char * ptr, size_t size, size_t n, void * out)
  {
    static_cast<std::string *>(out)->append(ptr, size * n);
    return size * n;
  }

  Action ask_ollama(const std::string & text, int number)
  {
    CURL * curl = curl_easy_init();
    if (!curl) {return {};}
    const json payload = {
      {"model", model_name_}, {"prompt", text}, {"system", SYSTEM_PROMPT},
      {"stream", false}, {"format", "json"},
      {"keep_alive", "30m"},                                          // keep the model in memory
      {"options", {{"num_predict", max_tokens_}, {"temperature", 0}}}};  // same command, same result
    // "replace": do not fail on invalid characters in the command
    const std::string body = payload.dump(-1, ' ', false, json::error_handler_t::replace);
    std::string response;
    Request request{this, number};
    curl_slist * headers = curl_slist_append(nullptr, "Content-Type: application/json");

    curl_easy_setopt(curl, CURLOPT_URL, url_.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, static_cast<long>(timeout_ * 1000));
    curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);   // report HTTP errors, e.g. 404
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, progress);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &request);

    const CURLcode res = curl_easy_perform(curl);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (res == CURLE_ABORTED_BY_CALLBACK) {return {};}
    if (res != CURLE_OK) {
      RCLCPP_ERROR(get_logger(), "Ollama request failed: %s", curl_easy_strerror(res));
      return {};
    }
    const json reply = json::parse(response, nullptr, false);
    if (!reply.is_object() || !reply.contains("response") || !reply["response"].is_string()) {
      RCLCPP_ERROR(get_logger(), "Unexpected reply from Ollama");
      return {};
    }
    return phase3_robot::parse_llm_action(reply["response"].get<std::string>());
  }

  // Publish the action and its velocity, unless a newer command came in
  void execute(const Action & action, int number)
  {
    const auto velocity = phase3_robot::action_to_velocity(action);
    std::lock_guard<std::mutex> lk(mu_);
    if (quit_ || number != latest_ || !rclcpp::ok()) {return;}

    std_msgs::msg::String out;
    out.data = action.to_json().dump();
    pub_res_->publish(out);
    RCLCPP_INFO(get_logger(), "Action: %s", out.data.c_str());
    if (!velocity) {
      RCLCPP_WARN(get_logger(), "'%s' is not connected to Nav2 yet", action.action.c_str());
      return;
    }
    geometry_msgs::msg::Twist twist;
    twist.linear.x  = velocity->first;
    twist.angular.z = velocity->second;
    pub_vel_->publish(twist);
    stop_at_.reset();
    if (velocity->first != 0.0 || velocity->second != 0.0) {
      stop_at_ = Clock::now() + std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(move_duration_));
    }
  }

  void auto_stop()
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_at_ && Clock::now() >= *stop_at_) {
      stop_at_.reset();
      pub_vel_->publish(geometry_msgs::msg::Twist());
    }
  }

  std::string url_, model_name_;
  int64_t max_tokens_{128};
  double timeout_{120.0}, move_duration_{2.0};

  std::mutex mu_;                          // protects the values below
  std::condition_variable cv_;
  std::optional<std::string> pending_;     // command waiting for the LLM
  std::optional<Clock::time_point> stop_at_;
  std::atomic<int> latest_{0};             // number of the newest command
  std::atomic<bool> quit_{false};
  std::thread worker_;

  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_res_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr pub_vel_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<LlmNodeCpp>());
  rclcpp::shutdown();
  return 0;
}
