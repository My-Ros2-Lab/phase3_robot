#!/usr/bin/env python3
"""
integrated_ai_node.py — Multi-modal AI fusion node for phase3_robot.

Fuses outputs from the AI nodes and produces a unified scene-understanding
report and behaviour recommendation.

Subscribes:
  /yolo/detections_json       (std_msgs/String)  YOLO JSON
  /pytorch/classification     (std_msgs/String)  PyTorch JSON
  /tflite/classification      (std_msgs/String)  TFLite JSON
  /onnx/classification        (std_msgs/String)  ONNX JSON
  /llm/response               (std_msgs/String)  LLM action JSON

Publishes:
  /ai/scene_report            (std_msgs/String)  fused JSON report
  /ai/recommended_action      (std_msgs/String)  action string

Parameters:
  max_age      (float)  ignore vision results older than this (s) [default: 3.0]
  llm_max_age  (float)  ignore LLM actions older than this (s)    [default: 10.0]

The report is published at 2 Hz. Old data is ignored, so the robot does not
react to something it saw a minute ago.
"""
import json
import time

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from phase3_robot.ai_utils import recommend_action, top_label, vote

SOURCES = {
    'yolo':    '/yolo/detections_json',
    'pytorch': '/pytorch/classification',
    'tflite':  '/tflite/classification',
    'onnx':    '/onnx/classification',
    'llm':     '/llm/response',
}


class IntegratedAiNode(Node):
    def __init__(self):
        super().__init__('integrated_ai_node')
        self.declare_parameter('max_age',     3.0)
        self.declare_parameter('llm_max_age', 10.0)

        # Most recent (data, arrival time) from each upstream node
        self.slots = {}

        for key, topic in SOURCES.items():
            self.create_subscription(
                String, topic, lambda m, k=key: self.store(k, m), 10)

        self.pub_report = self.create_publisher(String, '/ai/scene_report',       10)
        self.pub_action = self.create_publisher(String, '/ai/recommended_action', 10)

        # Fuse at 2 Hz (real time, also when the simulation is slow)
        self.create_timer(
            0.5, self.fuse, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info('IntegratedAiNode ready')

    def store(self, key: str, msg: String):
        """Parse incoming JSON and keep it with its arrival time."""
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict):
            self.get_logger().warn(f'{SOURCES[key]}: not a JSON object, ignored')
            return
        self.slots[key] = (data, time.monotonic())

    def fresh(self, key: str) -> dict:
        """Return the latest data, or {} if there is none or it is too old."""
        if key not in self.slots:
            return {}
        data, stamp = self.slots[key]
        param = 'llm_max_age' if key == 'llm' else 'max_age'
        return data if time.monotonic() - stamp < self.get_parameter(param).value else {}

    def fuse(self):
        data = {key: self.fresh(key) for key in SOURCES}

        detections = [str(d.get('class', '?'))
                      for d in data['yolo'].get('detections', [])]
        labels     = [top_label(data[k]) for k in ('pytorch', 'tflite', 'onnx')]
        llm_action = str(data['llm'].get('action', ''))
        action     = recommend_action(detections, llm_action)

        report = {
            'timestamp':          time.time(),
            'fresh_sources':      [k for k in SOURCES if data[k]],
            'yolo_detections':    detections,
            'pytorch_label':      labels[0],
            'tflite_label':       labels[1],
            'onnx_label':         labels[2],
            'voted_scene_label':  vote(labels),
            'llm_action':         llm_action,
            'recommended_action': action,
        }
        self.pub_report.publish(String(data=json.dumps(report)))
        self.pub_action.publish(String(data=action))


def main(args=None):
    rclpy.init(args=args)
    node = IntegratedAiNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
