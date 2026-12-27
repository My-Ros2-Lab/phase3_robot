#!/usr/bin/env python3
"""
yolo_node.py — YOLOv8n object detection node for phase3_robot.

Subscribes:
  /camera/image_raw          (sensor_msgs/Image)

Publishes:
  /yolo/detections           (vision_msgs/Detection2DArray)
  /yolo/detections_json      (std_msgs/String)   JSON summary

Parameters:
  model_path      (str)    .pt, .onnx or .tflite model  [default: 'yolov8n.pt']
  confidence      (float)  detection threshold          [default: 0.5]
  imgsz           (int)    model input size             [default: 320]
  num_threads     (int)    threads for .pt models       [default: 2]
  inference_rate  (float)  max images per second        [default: 5.0]

imgsz: 640 is more accurate but slower. An exported .onnx or .tflite model
only works with the size it was exported with.
"""
import json
import os

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import String
from vision_msgs.msg import (
    Detection2D, Detection2DArray, ObjectHypothesisWithPose)

from phase3_robot.throttled_image_node import ThrottledImageNode

try:
    import torch
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False


class YoloNode(ThrottledImageNode):
    def __init__(self):
        super().__init__('yolo_node')

        # ── Parameters ──────────────────────────────────────────────
        self.declare_parameter('model_path', 'yolov8n.pt')
        self.declare_parameter('confidence', 0.5)
        self.declare_parameter('imgsz',      320)
        # NOTE: use the number of physical CPU cores. More is often slower.
        self.declare_parameter('num_threads', 2)

        self.conf  = self.get_parameter('confidence').value
        self.imgsz = self.get_parameter('imgsz').value

        # ── Load model ───────────────────────────────────────────────
        self.model = None
        model_path = self.find_file('model_path')
        if not _YOLO_AVAILABLE:
            self.warn_stub('ultralytics not installed')
        elif not os.path.isfile(model_path):
            self.warn_stub(f'Model not found: {model_path}')
        else:
            torch.set_num_threads(self.get_parameter('num_threads').value)
            self.model = YOLO(model_path, task='detect')
            self.get_logger().info(f'YOLO loaded: {model_path}')

        # ── Publishers ───────────────────────────────────────────────
        self.pub_det  = self.create_publisher(
            Detection2DArray, '/yolo/detections', 10)
        self.pub_json = self.create_publisher(
            String, '/yolo/detections_json', 10)
        self.start()

    def process_image(self, rgb, header):
        """Run YOLO inference and publish the detections."""
        if self.model is None:
            self.pub_json.publish(
                String(data='{"detections": [], "note": "stub"}'))
            return

        # Ultralytics expects BGR images, like OpenCV
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        result = self.model.predict(
            bgr, conf=self.conf, imgsz=self.imgsz, device='cpu', verbose=False)[0]

        det_arr = Detection2DArray()
        det_arr.header = header
        items = []

        for box in result.boxes:
            cls   = int(box.cls[0])
            score = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(cls)
            hyp.hypothesis.score    = score

            d = Detection2D()
            d.header = header
            d.results.append(hyp)
            # Humble ships vision_msgs 4.x: bbox.center is a Pose2D with
            # {position: {x, y}, theta}, so center.x does not exist.
            d.bbox.center.position.x = (x1 + x2) / 2.0
            d.bbox.center.position.y = (y1 + y2) / 2.0
            d.bbox.size_x = x2 - x1
            d.bbox.size_y = y2 - y1
            det_arr.detections.append(d)

            items.append({
                'class':      result.names[cls],
                'confidence': round(score, 3),
                'box':        [round(v, 1) for v in (x1, y1, x2, y2)],
            })

        self.pub_det.publish(det_arr)
        self.pub_json.publish(String(data=json.dumps({'detections': items})))


def main(args=None):
    rclpy.init(args=args)
    node = YoloNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
