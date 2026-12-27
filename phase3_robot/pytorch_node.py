#!/usr/bin/env python3
"""
pytorch_node.py — PyTorch MobileNetV2 image classification for phase3_robot.

Subscribes:
  /camera/image_raw          (sensor_msgs/Image)

Publishes:
  /pytorch/classification    (std_msgs/String)  JSON top-k results

Parameters:
  model_path      (str)    TorchScript model file    [default: 'mobilenet_v2.pt']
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

from phase3_robot.ai_utils import preprocess_imagenet, top_k
from phase3_robot.throttled_image_node import ThrottledImageNode

try:
    import torch
    _TORCH = True
except ImportError:
    _TORCH = False


class PytorchNode(ThrottledImageNode):
    def __init__(self):
        super().__init__('pytorch_node')

        self.declare_parameter('model_path',  'mobilenet_v2.pt')
        self.declare_parameter('labels_path', 'imagenet_labels.txt')
        self.declare_parameter('top_k',       3)
        # NOTE: use the number of physical CPU cores. More is often slower.
        self.declare_parameter('num_threads', 2)

        self.top_k  = self.get_parameter('top_k').value
        self.labels = self.get_labels()

        # Load model
        self.model = None
        model_path = self.find_file('model_path')
        if not _TORCH:
            self.warn_stub('torch not installed')
        elif not os.path.isfile(model_path):
            self.warn_stub(f'Model not found: {model_path}')
        else:
            torch.set_num_threads(self.get_parameter('num_threads').value)
            self.model = torch.jit.load(model_path, map_location='cpu').eval()
            self.get_logger().info(f'PyTorch model loaded: {model_path}')

        self.pub = self.create_publisher(String, '/pytorch/classification', 10)
        self.start()

    def process_image(self, rgb, header):
        if self.model is None:
            self.pub.publish(String(data='{"top": [], "note": "stub"}'))
            return

        with torch.no_grad():
            out = self.model(torch.from_numpy(preprocess_imagenet(rgb)))
        probs = torch.softmax(out, dim=1)[0].numpy()

        result = top_k(probs, self.labels, self.top_k)
        self.pub.publish(String(data=json.dumps({'top': result})))


def main(args=None):
    rclpy.init(args=args)
    node = PytorchNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
