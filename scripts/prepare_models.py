#!/usr/bin/env python3
"""
prepare_models.py — Put all AI models into phase3_robot/models.

Models that are already there are kept. The others are downloaded or created.
First install the Python packages: pip3 install -r requirements.txt

Usage:
  python3 scripts/prepare_models.py
  python3 scripts/prepare_models.py --from ~/my_models   # copy the ones you have
Then rebuild with colcon.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')


def make_labels(path):
    # The class names come with torchvision, in the standard order
    from torchvision.models import ResNet18_Weights
    names = ResNet18_Weights.IMAGENET1K_V1.meta['categories']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(names) + '\n')


def make_mobilenet(path):
    import torch
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1).eval()
    torch.jit.trace(model, torch.zeros(1, 3, 224, 224)).save(path)


def make_resnet(path):
    import torch
    from torchvision.models import ResNet18_Weights, resnet18
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
    torch.onnx.export(
        model, torch.zeros(1, 3, 224, 224), path,
        dynamo=False,        # the older exporter (PyTorch 2.9+ changed the default)
        opset_version=17, input_names=['input'], output_names=['output'],
        dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}})


def make_yolo_pt(path):
    from ultralytics import YOLO
    YOLO(path)               # downloads yolov8n.pt to this path


def make_yolo_onnx(path):
    from ultralytics import YOLO
    # imgsz 320 is much faster on a CPU than 640
    YOLO(os.path.join(MODELS, 'yolov8n.pt')).export(format='onnx', imgsz=320, opset=17)


TFLITE_CODE = """
import sys
import tensorflow as tf
model = tf.keras.applications.MobileNetV2(weights='imagenet')
data = tf.lite.TFLiteConverter.from_keras_model(model).convert()
open(sys.argv[1], 'wb').write(data)
"""


def make_tflite(path):
    """
    Convert Keras MobileNetV2. Only this step needs TensorFlow, so it goes into
    a temporary environment and cannot change your ROS 2 Python packages.
    """
    print('          installing TensorFlow temporarily (a few hundred MB)...', flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        python = os.path.join(tmp, 'bin', 'python')
        env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        try:
            subprocess.run([sys.executable, '-m', 'venv', tmp], check=True)
        except subprocess.CalledProcessError:
            raise RuntimeError('run "sudo apt install python3-venv" first') from None
        if subprocess.run(
                [python, '-m', 'pip', 'install', '-q', '--no-cache-dir',
                 'tensorflow-cpu==2.15.1', 'numpy<2'], env=env).returncode:
            raise RuntimeError('TensorFlow 2.15.1 could not be installed (needs Python 3.9-3.11)')
        if subprocess.run([python, '-c', TFLITE_CODE, path], env=env).returncode:
            raise RuntimeError('conversion failed, see the message above')


def fix_onnx_version(path):
    """ONNX Runtime 1.16.3 (the C++ nodes) reads file format 9 or older."""
    try:
        import onnx
    except ImportError:
        return
    model = onnx.load(path)
    if model.ir_version > 9:
        model.ir_version = 9
        onnx.save(model, path)
        print(f'          {os.path.basename(path)}: saved in format 9 for ONNX Runtime 1.16.3')


STEPS = [
    ('imagenet_labels.txt',  make_labels),
    ('mobilenet_v2.pt',      make_mobilenet),
    ('resnet18.onnx',        make_resnet),
    ('yolov8n.pt',           make_yolo_pt),
    ('yolov8n.onnx',         make_yolo_onnx),
    ('mobilenet_v2.tflite',  make_tflite),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--from', dest='folders', nargs='+', default=[], metavar='FOLDER',
        help='folders with models you already have')
    args = parser.parse_args()
    os.makedirs(MODELS, exist_ok=True)

    failed = []
    for name, make in STEPS:
        path = os.path.join(MODELS, name)
        if os.path.isfile(path):
            print(f'[ok]      {name}')
            continue
        found = [os.path.join(os.path.expanduser(d), name) for d in args.folders]
        found = [p for p in found if os.path.isfile(p)]
        if found:
            shutil.copy(found[0], path)
            if name.endswith('.onnx'):
                fix_onnx_version(path)
            print(f'[copied]  {name}  from {found[0]}')
            continue
        try:
            make(path)
            if not os.path.isfile(path):
                raise RuntimeError('file was not created')
            if name.endswith('.onnx'):
                fix_onnx_version(path)
            print(f'[created] {name}')
        except Exception as e:
            failed.append(name)
            print(f'[FAILED]  {name}: {e}')

    if failed:
        print(f'\nMissing: {", ".join(failed)}. '
              'Those nodes will run in stub mode (empty results).')
        raise SystemExit(1)
    print('\nAll models ready. Now rebuild: '
          'colcon build --packages-select phase3_robot')


if __name__ == '__main__':
    main()
