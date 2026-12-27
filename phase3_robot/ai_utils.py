"""
ai_utils.py — Shared logic for the AI nodes. No ROS in here, so it can be
unit-tested without starting anything (see test/test_ai_utils.py).

The C++ nodes use the same rules: include/phase3_robot/ai_utils.hpp
"""
import json
import os

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Objects the robot should slow down for
SLOW_DOWN_CLASSES = {'person', 'cat', 'dog', 'chair', 'couch', 'bed'}


# ── Files ────────────────────────────────────────────────────────────────────

def resolve_model_path(name: str, share_dir: str = '') -> str:
    """
    Find a model or labels file.

    1. The path as given (full path, or relative to the current folder)
    2. The package's installed models/ folder
    Returns the name unchanged if it is in neither place.
    """
    name = os.path.expanduser(name)
    if os.path.isfile(name):
        return os.path.abspath(name)
    in_share = os.path.join(share_dir, 'models', name)
    if share_dir and os.path.isfile(in_share):
        return in_share
    return name


def load_labels(path: str) -> list:
    """Read one class name per line. Returns [] if the file is missing."""
    if not os.path.isfile(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


# ── Image pre-processing ─────────────────────────────────────────────────────

def center_crop_resize(img: np.ndarray, size: int = 224) -> np.ndarray:
    """
    Cut out the centre square and resize it, without squashing the image.

    Same result as the standard "resize short side to 256, crop 224".
    """
    h, w = img.shape[:2]
    side = max(1, round(min(h, w) * 224 / 256))
    top, left = (h - side) // 2, (w - side) // 2
    crop = img[top:top + side, left:left + side]
    interp = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)


def preprocess_imagenet(rgb: np.ndarray, size: int = 224) -> np.ndarray:
    """RGB image -> float32 [1, 3, H, W] with ImageNet mean/std (PyTorch, ONNX)."""
    img = center_crop_resize(rgb, size).astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None])


def preprocess_keras(rgb: np.ndarray, size: int = 224, dtype=np.float32) -> np.ndarray:
    """
    RGB image -> [1, H, W, 3] for the Keras MobileNetV2 TF Lite model.

    Keras MobileNetV2 expects [-1, 1], NOT the ImageNet mean/std of PyTorch.
    uint8 models take the raw pixels.
    """
    img = center_crop_resize(rgb, size)
    if dtype == np.uint8:
        return img[None]
    return (img.astype(np.float32) / 127.5 - 1.0)[None]


# ── Classification results ───────────────────────────────────────────────────

def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def top_k(probs: np.ndarray, labels: list, k: int) -> list:
    """Return [{'label': ..., 'score': ...}, ...], best first."""
    # Models from TF Hub have 1001 outputs (index 0 = background)
    offset = 1 if len(probs) == 1001 and len(labels) == 1000 else 0
    result = []
    for idx in np.argsort(probs)[::-1][:k]:
        li = int(idx) - offset
        label = labels[li] if 0 <= li < len(labels) else str(int(idx))
        result.append({'label': label, 'score': round(float(probs[idx]), 4)})
    return result


# ── LLM commands ─────────────────────────────────────────────────────────────

STOP_WORDS = {'stop', 'halt', 'freeze', 'stop now', 'emergency stop'}


def is_stop_command(text: str) -> bool:
    """True for plain stop commands, which must not wait for the LLM."""
    return text.strip().strip('.!').strip().lower() in STOP_WORDS


def parse_llm_action(text: str) -> dict:
    """
    Turn the LLM's reply into {'action', 'target', 'speed'} (always strings).

    Anything that cannot be understood becomes a stop.
    """
    stop = {'action': 'stop', 'target': '', 'speed': 'normal'}
    start, end = text.find('{'), text.rfind('}')
    if start == -1 or end <= start:
        return stop
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return stop
    if not isinstance(data, dict) or not isinstance(data.get('action'), str):
        return stop
    return {
        'action': data['action'].strip().lower(),
        'target': str(data.get('target') or '').strip().lower(),
        'speed':  str(data.get('speed') or 'normal').strip().lower(),
    }


def action_to_velocity(action: dict):
    """
    Map an action to (linear.x, angular.z).

    Returns None for go_to / look, which are not direct motions.
    In ROS, a positive angular.z turns LEFT.
    """
    act, target = action['action'], action['target']
    speed = {'slow': 0.1, 'normal': 0.2, 'fast': 0.4}.get(action['speed'], 0.2)
    if act == 'stop':
        return 0.0, 0.0
    if act == 'move':
        back = any(w in target for w in ('back', 'reverse'))
        return (-speed if back else speed), 0.0
    if act == 'turn':
        if 'left' in target:
            return 0.0, 0.5
        if 'right' in target:
            return 0.0, -0.5
        return 0.0, 0.0      # no clear direction: do not guess
    if act in ('go_to', 'look'):
        return None
    return 0.0, 0.0


# ── Fusion ───────────────────────────────────────────────────────────────────

def top_label(data: dict) -> str:
    """Best label of a classification result, or 'unknown'."""
    top = data.get('top') or []
    return str(top[0].get('label', 'unknown')) if top else 'unknown'


def vote(labels: list) -> str:
    """Majority vote. 'unknown' never wins against a real label."""
    known = [x for x in labels if x != 'unknown']
    if not known:
        return 'unknown'
    # On a tie, the first label in the list wins
    return max(known, key=lambda x: (known.count(x), -known.index(x)))


def recommend_action(detections: list, llm_action: str) -> str:
    """Rule-based action from what the robot sees and what the user asked."""
    if any(str(d).lower() in SLOW_DOWN_CLASSES for d in detections):
        return 'slow_down'
    if llm_action and llm_action != 'unknown':
        return llm_action
    return 'continue'
