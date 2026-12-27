"""Unit tests for phase3_robot/ai_utils.py (no ROS needed)."""
import json

import numpy as np
import pytest

from phase3_robot import ai_utils as u


# ── Files ────────────────────────────────────────────────────────────────────

def test_model_path_prefers_given_file_then_share(tmp_path, monkeypatch):
    (tmp_path / 'share' / 'models').mkdir(parents=True)
    shared = tmp_path / 'share' / 'models' / 'm.onnx'
    shared.write_text('x')
    monkeypatch.chdir(tmp_path)
    share = str(tmp_path / 'share')
    assert u.resolve_model_path('m.onnx', share) == str(shared)
    (tmp_path / 'm.onnx').write_text('y')
    assert u.resolve_model_path('m.onnx', share) == str(tmp_path / 'm.onnx')
    assert u.resolve_model_path('missing.onnx', share) == 'missing.onnx'


def test_load_labels(tmp_path):
    f = tmp_path / 'labels.txt'
    f.write_text('tench\ngoldfish\n\n')
    assert u.load_labels(str(f)) == ['tench', 'goldfish']
    assert u.load_labels('/no/such/file') == []


# ── Pre-processing ───────────────────────────────────────────────────────────

@pytest.mark.parametrize('h, w', [(480, 640), (640, 480), (100, 100), (3, 5)])
def test_preprocess_shapes(h, w):
    img = np.zeros((h, w, 3), np.uint8)
    assert u.preprocess_imagenet(img).shape == (1, 3, 224, 224)
    assert u.preprocess_keras(img).shape == (1, 224, 224, 3)


def test_keras_uses_minus_one_to_one():
    black, white = np.zeros((64, 64, 3), np.uint8), np.full((64, 64, 3), 255, np.uint8)
    assert u.preprocess_keras(black).min() == -1.0
    assert u.preprocess_keras(white).max() == 1.0


def test_imagenet_uses_mean_std_and_keeps_channel_order():
    red = np.zeros((64, 64, 3), np.uint8)
    red[..., 0] = 255
    out = u.preprocess_imagenet(red)[0, :, 0, 0]
    expected = (np.array([1.0, 0.0, 0.0]) - u.IMAGENET_MEAN) / u.IMAGENET_STD
    assert out == pytest.approx(expected, abs=1e-5)


def test_quantised_model_gets_raw_pixels():
    img = np.full((64, 64, 3), 200, np.uint8)
    out = u.preprocess_keras(img, dtype=np.uint8)
    assert out.dtype == np.uint8 and out.max() == 200


# ── Classification ───────────────────────────────────────────────────────────

def test_softmax_and_top_k():
    probs = u.softmax(np.array([1.0, 3.0, 2.0]))
    assert probs.sum() == pytest.approx(1.0)
    top = u.top_k(probs, ['a', 'b', 'c'], 2)
    assert [t['label'] for t in top] == ['b', 'c']
    json.dumps(top)     # must be plain Python types


def test_top_k_handles_missing_labels_and_background_class():
    assert u.top_k(np.array([0.1, 0.9]), [], 1)[0]['label'] == '1'
    scores = np.zeros(1001)
    scores[259] = 1.0
    labels = [str(i) for i in range(1000)]
    assert u.top_k(scores, labels, 1)[0]['label'] == '258'


# ── LLM ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize('text', ['stop', 'STOP!', ' Stop. ', 'emergency stop'])
def test_stop_does_not_wait_for_llm(text):
    assert u.is_stop_command(text)


@pytest.mark.parametrize('text', ['do not stop', 'stop at the door', 'turn left', ''])
def test_other_commands_go_to_llm(text):
    assert not u.is_stop_command(text)


@pytest.mark.parametrize('reply, expected', [
    ('{"action":"move","target":"forward","speed":"slow"}', (0.1, 0.0)),
    ('{"action":"move","target":"backward","speed":"normal"}', (-0.2, 0.0)),
    ('Sure! {"action":"Turn","target":"LEFT","speed":"fast"} Done.', (0.0, 0.5)),
    ('{"action":"turn","target":"right"}', (0.0, -0.5)),
    ('{"action":"turn","target":null}', (0.0, 0.0)),
    ('{"action":"stop"}', (0.0, 0.0)),
    ('{"action":"go_to","target":"kitchen"}', None),
    # Everything that cannot be understood must stop the robot
    ('I will move forward', (0.0, 0.0)),
    ('{"action": 5}', (0.0, 0.0)),
    ('{"action":"dance"}', (0.0, 0.0)),
    ('{broken}', (0.0, 0.0)),
    ('} {', (0.0, 0.0)),
])
def test_llm_reply_to_velocity(reply, expected):
    assert u.action_to_velocity(u.parse_llm_action(reply)) == expected


# ── Fusion ───────────────────────────────────────────────────────────────────

def test_vote():
    assert u.vote(['cat', 'dog', 'dog']) == 'dog'
    assert u.vote(['cat', 'unknown', 'unknown']) == 'cat'
    assert u.vote(['cat', 'dog', 'bus']) == 'cat'
    assert u.vote(['unknown'] * 3) == 'unknown'


def test_top_label():
    assert u.top_label({'top': [{'label': 'cat', 'score': 1.0}]}) == 'cat'
    assert u.top_label({'top': [], 'note': 'stub'}) == 'unknown'
    assert u.top_label({}) == 'unknown'


def test_recommend_action():
    assert u.recommend_action(['Person'], 'move') == 'slow_down'
    assert u.recommend_action(['car'], 'move') == 'move'
    assert u.recommend_action([], 'stop') == 'stop'
    assert u.recommend_action([], '') == 'continue'
    assert u.recommend_action([0], '') == 'continue'     # numbers must not crash
