#!/usr/bin/env python3
"""
onnx_node.py — ONNX Runtime ResNet-18 image classification for phase3_robot.

Subscribes:
  /camera/image_raw          (sensor_msgs/Image)

Publishes:
  /onnx/classification       (std_msgs/String)  JSON top-k results

Parameters:
  model_path      (str)    path to .onnx model       [default: 'resnet18.onnx']
  labels_path     (str)    ImageNet labels text file [default: 'imagenet_labels.txt']
  top_k           (int)    number of top predictions [default: 3]
  num_threads     (int)    inference threads         [default: 2]
  inference_rate  (float)  max images per second     [default: 5.0]

Create the model once: python3 scripts/prepare_models.py
"""
import json
import os

import rclpy
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import String

from phase3_robot.ai_utils import preprocess_imagenet, softmax, top_k
from phase3_robot.throttled_image_node import ThrottledImageNode

try:
    import onnxruntime as ort
    _ORT = True
except ImportError:
    _ORT = False


class OnnxNode(ThrottledImageNode):
    def __init__(self):
        super().__init__('onnx_node')

        self.declare_parameter('model_path',  'resnet18.onnx')
        self.declare_parameter('labels_path', 'imagenet_labels.txt')
        self.declare_parameter('top_k',       3)
        # NOTE: use the number of physical CPU cores. More is often slower.
        self.declare_parameter('num_threads', 2)

        self.top_k  = self.get_parameter('top_k').value
        self.labels = self.get_labels()

        # Load ONNX session
        self.session = None
        model_path = self.find_file('model_path')
        if not _ORT:
            self.warn_stub('onnxruntime not installed')
        elif not os.path.isfile(model_path):
            self.warn_stub(f'Model not found: {model_path}')
        else:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.get_parameter('num_threads').value
            self.session = ort.InferenceSession(
                model_path, sess_options=opts,
                providers=['CPUExecutionProvider'])
            self.input_name = self.session.get_inputs()[0].name
            self.get_logger().info(f'ONNX model loaded: {model_path}')

        self.pub = self.create_publisher(String, '/onnx/classification', 10)
        self.start()

    def process_image(self, rgb, header):
        if self.session is None:
            self.pub.publish(String(data='{"top": [], "note": "stub"}'))
            return

        out = self.session.run(None, {self.input_name: preprocess_imagenet(rgb)})
        # ResNet outputs raw scores, softmax turns them into probabilities
        probs = softmax(out[0][0])

        result = top_k(probs, self.labels, self.top_k)
        self.pub.publish(String(data=json.dumps({'top': result})))


def main(args=None):
    rclpy.init(args=args)
    node = OnnxNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
