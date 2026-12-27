#!/usr/bin/env python3
"""
llm_node.py — Ollama LLM command-parser node for phase3_robot.

The node receives natural-language commands (e.g. "move forward slowly"),
sends them to a local Ollama server, and publishes a structured JSON action.

Subscribes:
  /llm/command               (std_msgs/String)  free-text command

Publishes:
  /llm/response              (std_msgs/String)  JSON { action, target, speed }
  /cmd_vel                   (geometry_msgs/Twist)  for move / turn / stop

Parameters:
  ollama_url     (str)    base URL of Ollama server  [default: 'http://localhost:11434']
  model_name     (str)    Ollama model tag           [default: 'mistral']
  max_tokens     (int)    max tokens to generate     [default: 128]
  timeout        (float)  HTTP request timeout (s)   [default: 120.0]
  move_duration  (float)  stop by itself after (s)   [default: 2.0]

SAFETY: "stop" acts immediately and does not wait for the LLM. Every move or
turn also ends by itself after move_duration. This is still not a replacement
for a real emergency stop.

go_to / look are only published on /llm/response. They are not connected to
Nav2 yet.

Test Ollama first (outside ROS):  ollama run mistral "Say hello"
"""
import json
import threading
import time

import rclpy
import requests
from geometry_msgs.msg import Twist
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from phase3_robot.ai_utils import (
    action_to_velocity, is_stop_command, parse_llm_action)

SYSTEM_PROMPT = (
    'You are a robot command parser. '
    'Given a natural-language command, reply ONLY with a JSON object:\n'
    '{"action":"<move|stop|turn|go_to|look>",'
    '"target":"<forward|backward|left|right|location>",'
    '"speed":"<slow|normal|fast>"}\n'
    'No prose, no explanation, just the JSON.'
)
STOP = {'action': 'stop', 'target': '', 'speed': 'normal'}


class LlmNode(Node):
    def __init__(self):
        super().__init__('llm_node')

        self.declare_parameter('ollama_url',    'http://localhost:11434')
        self.declare_parameter('model_name',    'mistral')
        self.declare_parameter('max_tokens',    128)
        # NOTE: slow CPUs need long, especially while the model loads
        self.declare_parameter('timeout',       120.0)
        self.declare_parameter('move_duration', 2.0)

        self.url           = self.get_parameter('ollama_url').value + '/api/generate'
        self.model_name    = self.get_parameter('model_name').value
        self.max_tokens    = self.get_parameter('max_tokens').value
        self.timeout       = self.get_parameter('timeout').value
        self.move_duration = self.get_parameter('move_duration').value

        self.lock    = threading.Lock()
        self.latest  = 0        # number of the newest command
        self.stop_at = None     # when to end the current motion

        self.pub_res = self.create_publisher(String, '/llm/response', 10)
        self.pub_vel = self.create_publisher(Twist,  '/cmd_vel',      10)
        self.sub     = self.create_subscription(
            String, '/llm/command', self.command_cb, 10)
        self.create_timer(
            0.05, self.auto_stop, clock=Clock(clock_type=ClockType.STEADY_TIME))

        self.get_logger().info(f'LlmNode ready | Model: {self.model_name}')

    def command_cb(self, msg: String):
        text = msg.data
        self.get_logger().info(f'Command: {text}')
        with self.lock:
            self.latest += 1        # replies to older commands are now ignored
            number = self.latest

        if is_stop_command(text):
            self.execute(dict(STOP), number)
            return
        # An LLM call can take many seconds: do not block the ROS spinner
        threading.Thread(
            target=self.process, args=(text, number), daemon=True).start()

    def process(self, text: str, number: int):
        payload = {
            'model':      self.model_name,
            'prompt':     text,
            'system':     SYSTEM_PROMPT,
            'stream':     False,
            'format':     'json',
            'keep_alive': '30m',        # keep the model in memory
            'options':    {'num_predict': self.max_tokens,
                           'temperature': 0},   # same command, same result
        }
        try:
            r = requests.post(self.url, json=payload, timeout=self.timeout)
            r.raise_for_status()
            action = parse_llm_action(r.json().get('response', ''))
        except (requests.RequestException, ValueError) as e:
            self.get_logger().error(f'Ollama request failed: {e}')
            action = dict(STOP, note='ollama_error')
        self.execute(action, number)

    def execute(self, action: dict, number: int):
        """Publish the action and its velocity, unless a newer command came in."""
        velocity = action_to_velocity(action)
        with self.lock:
            if number != self.latest or not rclpy.ok():
                return
            self.pub_res.publish(String(data=json.dumps(action)))
            self.get_logger().info(f'Action: {action}')
            if velocity is None:
                self.get_logger().warn(
                    f"'{action['action']}' is not connected to Nav2 yet")
                return
            twist = Twist()
            twist.linear.x, twist.angular.z = velocity
            self.pub_vel.publish(twist)
            moving = any(velocity)
            self.stop_at = time.monotonic() + self.move_duration if moving else None

    def auto_stop(self):
        with self.lock:
            if self.stop_at is not None and time.monotonic() >= self.stop_at:
                self.stop_at = None
                self.pub_vel.publish(Twist())


def main(args=None):
    rclpy.init(args=args)
    node = LlmNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
