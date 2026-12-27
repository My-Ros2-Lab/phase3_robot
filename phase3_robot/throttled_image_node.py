"""
throttled_image_node.py — Base class for all camera AI nodes.

Running a model on every camera frame overloads the CPU. This class keeps
only the newest image and calls process_image() at most `inference_rate`
times per second (throttling).
"""
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge, CvBridgeError
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from phase3_robot.ai_utils import load_labels, resolve_model_path


class ThrottledImageNode(Node):
    def __init__(self, name: str):
        super().__init__(name)
        self.declare_parameter('image_topic', '/camera/image_raw')
        # NOTE: inference_rate is a maximum. If the node cannot reach it, your
        # CPU is too slow for this model: lower the rate.
        self.declare_parameter('inference_rate', 5.0)
        # Reliable: large images are lost otherwise, especially on WSL2. Set this
        # to false only if your camera driver publishes as 'best effort'.
        self.declare_parameter('reliable', True)
        self.share_dir = get_package_share_directory('phase3_robot')
        self.bridge = CvBridge()
        self.latest_frame = None

    def start(self):
        """Call at the end of __init__, once the model is loaded."""
        topic = self.get_parameter('image_topic').value
        rate = float(self.get_parameter('inference_rate').value)
        if rate <= 0.0:
            raise ValueError('inference_rate must be greater than 0')
        # Queue of 1: only the newest image matters
        reliable = self.get_parameter('reliable').value
        qos = QoSProfile(depth=1, reliability=(
            ReliabilityPolicy.RELIABLE if reliable
            else ReliabilityPolicy.BEST_EFFORT))
        self.sub = self.create_subscription(Image, topic, self.image_cb, qos)
        # Real (steady) time, not simulation time: this protects the real CPU
        self.timer = self.create_timer(
            1.0 / rate, self.run_inference,
            clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(
            f'Ready: {topic} at up to {rate:g} images per second')

    def image_cb(self, msg: Image):
        # Just store, do not process
        self.latest_frame = msg

    def run_inference(self):
        if self.latest_frame is None:
            return
        msg, self.latest_frame = self.latest_frame, None   # use each frame once
        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, 'rgb8')
        except CvBridgeError as e:
            self.get_logger().error(f'CvBridge: {e}')
            return
        self.process_image(rgb, msg.header)

    def process_image(self, rgb, header):
        raise NotImplementedError

    # ── Helpers for the nodes ────────────────────────────────────────────────
    def find_file(self, param: str) -> str:
        """Full path of the file named in a parameter."""
        return resolve_model_path(self.get_parameter(param).value, self.share_dir)

    def get_labels(self) -> list:
        path = self.find_file('labels_path')
        labels = load_labels(path)
        if labels:
            self.get_logger().info(f'Loaded {len(labels)} labels')
        else:
            self.get_logger().warn(
                f'Labels not found: {path} - class numbers will be shown')
        return labels

    def warn_stub(self, reason: str):
        """Without a model the node keeps running and publishes empty results."""
        self.get_logger().warn(
            f'{reason} - stub mode (empty results). '
            'Run scripts/prepare_models.py, then rebuild.')
