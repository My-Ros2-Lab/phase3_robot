#!/usr/bin/env python3
"""
tflite_node.py — TensorFlow Lite MobileNetV2 image classification for phase3_robot.

Subscribes:
  /camera/image_raw           (sensor_msgs/Image)

Publishes:
  /tflite/classification      (std_msgs/String)  JSON top-k results

Parameters:
  model_path      (str)    path to .tflite model     [default: 'mobilenet_v2.tflite']
  labels_path     (str)    ImageNet labels text file [default: 'imagenet_labels.txt']
  top_k           (int)    number of top predictions [default: 3]
  num_threads     (int)    inference threads         [default: 2]
  inference_rate  (float)  max images per second     [default: 5.0]

Create the model once: python3 scripts/prepare_models.py
"""
import json
import os

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import String

from phase3_robot.ai_utils import preprocess_keras, top_k
from phase3_robot.throttled_image_node import ThrottledImageNode

try:
    import tflite_runtime.interpreter as tflite
    _TFLITE = True
except ImportError:
    try:
        import tensorflow as tf      # Fallback to full TensorFlow
        tflite = tf.lite
        _TFLITE = True
    except ImportError:
        _TFLITE = False


class TfliteNode(ThrottledImageNode):
    def __init__(self):
        super().__init__('tflite_node')

        self.declare_parameter('model_path',  'mobilenet_v2.tflite')
        self.declare_parameter('labels_path', 'imagenet_labels.txt')
        self.declare_parameter('top_k',       3)
        # NOTE: use the number of physical CPU cores. More is often slower.
        self.declare_parameter('num_threads', 2)

        self.top_k  = self.get_parameter('top_k').value
        self.labels = self.get_labels()

        # Load interpreter
        self.interp = None
        model_path = self.find_file('model_path')
        if not _TFLITE:
            self.warn_stub('tflite_runtime not installed')
        elif not os.path.isfile(model_path):
            self.warn_stub(f'Model not found: {model_path}')
        else:
            self.interp = tflite.Interpreter(
                model_path=model_path,
                num_threads=self.get_parameter('num_threads').value)
            self.interp.allocate_tensors()
            self.inp = self.interp.get_input_details()[0]
            self.out = self.interp.get_output_details()[0]
            self.get_logger().info(
                f"TFLite model loaded: {model_path} input={list(self.inp['shape'])}")

        self.pub = self.create_publisher(String, '/tflite/classification', 10)
        self.start()

    def process_image(self, rgb, header):
        if self.interp is None:
            self.pub.publish(String(data='{"top": [], "note": "stub"}'))
            return

        size = int(self.inp['shape'][1])      # [1, H, W, 3]
        self.interp.set_tensor(
            self.inp['index'], preprocess_keras(rgb, size, self.inp['dtype']))
        self.interp.invoke()
        output = self.interp.get_tensor(self.out['index'])[0]

        # Quantised models return integers: convert to scores
        if self.out['dtype'] in (np.uint8, np.int8):
            scale, zero = self.out['quantization']
            output = (output.astype(np.float32) - zero) * scale

        result = top_k(output, self.labels, self.top_k)
        self.pub.publish(String(data=json.dumps({'top': result})))


def main(args=None):
    rclpy.init(args=args)
    node = TfliteNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
