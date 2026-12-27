"""
Integration test: starts the real Python and C++ nodes and checks that they
work together. Needs no Gazebo, no AI models and no Ollama: a small fake
Ollama server in this file answers the LLM nodes.

The Python nodes run in namespace /py and the C++ nodes in /cpp.
"""
import http.server
import json
import os
import threading
import time
import unittest

import launch
import launch_testing.actions
import pytest
import rclpy
from geometry_msgs.msg import Twist
from launch_ros.actions import Node
from rclpy.qos import ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

# Own ROS domain: a robot that is already running must not disturb the test
os.environ['ROS_DOMAIN_ID'] = str(80 + os.getpid() % 20)

LANGUAGES = ('py', 'cpp')
VISION = {'yolo': '/yolo/detections_json', 'pytorch': '/pytorch/classification',
          'tflite': '/tflite/classification', 'onnx': '/onnx/classification'}


class FakeOllama(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        prompt = body['prompt']
        if 'slowly thinking' in prompt:
            time.sleep(3.0)
        if 'server error' in prompt:
            self.send_error(500)
            return
        action = {'action': 'turn', 'target': 'left', 'speed': 'normal'}
        if 'forward' in prompt:
            action = {'action': 'move', 'target': 'forward', 'speed': 'slow'}
        # Like the real Ollama: JSON inside a JSON string, so quotes are escaped
        data = json.dumps({'response': json.dumps(action), 'done': True}).encode()
        try:
            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass     # the node cancelled this request

    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), FakeOllama)
threading.Thread(target=server.serve_forever, daemon=True).start()
OLLAMA_URL = f'http://127.0.0.1:{server.server_port}'


@pytest.mark.launch_test
def generate_test_description():
    nodes = []
    for lang in LANGUAGES:
        def node(name, params, remaps=()):
            exe = f'{name}_node.py' if lang == 'py' else f'{name}_node_cpp'
            return Node(
                package='phase3_robot', executable=exe, name=f'{name}_node',
                namespace=lang, parameters=[params], output='screen',
                # Absolute topics such as /cmd_vel go to /py/cmd_vel, /cpp/cmd_vel
                remappings=[(t, f'/{lang}{t}') for t in remaps])

        for name, topic in VISION.items():
            nodes.append(node(
                name, {'model_path': 'no_model', 'inference_rate': 5.0}, [topic]))
        nodes.append(node(
            'llm', {'ollama_url': OLLAMA_URL, 'move_duration': 0.5, 'timeout': 10.0},
            ['/llm/command', '/llm/response', '/cmd_vel']))
        nodes.append(node(
            'integrated_ai', {'max_age': 1.0},
            [*VISION.values(), '/llm/response', '/ai/scene_report',
             '/ai/recommended_action']))
    return launch.LaunchDescription(
        nodes + [launch_testing.actions.ReadyToTest()])


class TestNodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = rclpy.create_node('phase3_tester')

    def tearDown(self):
        self.node.destroy_node()

    # ── Helpers ──────────────────────────────────────────────────────────────
    def listen(self, msg_type, topic):
        received = []
        self.node.create_subscription(msg_type, topic, received.append, 10)
        return received

    def publisher(self, msg_type, topic):
        pub = self.node.create_publisher(msg_type, topic, 10)
        self.wait(lambda: pub.get_subscription_count() > 0, 90, f'{topic}: nobody listens')
        return pub

    def spin(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def wait(self, condition, timeout, message):
        end = time.time() + timeout
        while time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if condition():
                return
        self.fail(message)

    def llm(self, lang):
        vel = self.listen(Twist, f'/{lang}/cmd_vel')
        pub = self.publisher(String, f'/{lang}/llm/command')
        self.wait(lambda: self.node.count_publishers(f'/{lang}/cmd_vel') > 0, 90, 'no node')
        self.spin(0.5)
        return pub, vel

    # ── Tests ────────────────────────────────────────────────────────────────
    def test_vision_nodes_run_and_are_throttled(self):
        out = {(la, n): self.listen(String, f'/{la}{t}')
               for la in LANGUAGES for n, t in VISION.items()}
        cam = self.node.create_publisher(Image, '/camera/image_raw', 10)
        self.wait(lambda: cam.get_subscription_count() == 8, 120, 'vision nodes missing')
        # Best effort loses large camera images
        for info in self.node.get_subscriptions_info_by_topic('/camera/image_raw'):
            self.assertEqual(
                info.qos_profile.reliability, ReliabilityPolicy.RELIABLE, info.node_name)

        img = Image(height=48, width=64, encoding='rgb8', step=192, data=bytes(48 * 192))
        end = time.time() + 4.0
        while time.time() < end:        # about 30 images per second
            cam.publish(img)
            self.spin(0.03)
        for key, msgs in out.items():
            # 5 per second for 4 seconds, with some margin for slow machines
            self.assertGreaterEqual(len(msgs), 5, f'{key}: too few results')
            self.assertLessEqual(len(msgs), 24, f'{key}: not throttled')
            json.loads(msgs[-1].data)

    def test_llm_command_moves_then_stops_by_itself(self):
        for lang in LANGUAGES:
            with self.subTest(lang):
                pub, vel = self.llm(lang)
                pub.publish(String(data='turn left'))
                self.wait(lambda: len(vel) >= 2, 10, 'robot did not move and stop')
                self.assertGreater(vel[0].angular.z, 0.0, 'left must be positive')
                self.assertEqual(vel[1], Twist())

    def test_stop_beats_a_slow_llm_reply(self):
        for lang in LANGUAGES:
            with self.subTest(lang):
                pub, vel = self.llm(lang)
                pub.publish(String(data='forward, slowly thinking'))
                self.spin(0.5)
                start = time.time()
                pub.publish(String(data='stop'))
                self.wait(lambda: vel, 2, 'stop did not act')
                self.assertLess(time.time() - start, 1.0)
                self.spin(4.0)      # the late "forward" reply must be ignored
                self.assertTrue(all(v == Twist() for v in vel))

    def test_ollama_error_stops_the_robot(self):
        for lang in LANGUAGES:
            with self.subTest(lang):
                pub, vel = self.llm(lang)
                pub.publish(String(data='server error'))
                self.wait(lambda: vel, 10, 'no stop after an error')
                self.assertEqual(vel[0], Twist())

    def test_fusion_reacts_and_forgets_old_data(self):
        for lang in LANGUAGES:
            with self.subTest(lang):
                actions = self.listen(String, f'/{lang}/ai/recommended_action')
                reports = self.listen(String, f'/{lang}/ai/scene_report')
                yolo = self.publisher(String, f'/{lang}/yolo/detections_json')
                self.spin(0.5)
                yolo.publish(String(data='this is not JSON'))
                yolo.publish(String(data='{"detections": [{"class": 0}]}'))
                yolo.publish(String(data='{"detections": [{"class": "person"}]}'))
                self.wait(lambda: any(a.data == 'slow_down' for a in actions), 5,
                          'did not slow down for a person')
                self.wait(lambda: any('yolo' in json.loads(r.data)['fresh_sources']
                                      for r in reports), 5, 'yolo not in the report')
                self.wait(lambda: actions[-1].data == 'continue', 5,
                          'still reacts to an old detection')
