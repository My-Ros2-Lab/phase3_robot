# AI models

`python3 scripts/prepare_models.py` puts the models here. Rebuild afterwards.
Git ignores the model files, because they are large.

| File | Used by |
|---|---|
| `yolov8n.pt` | YOLO (Python) |
| `yolov8n.onnx` | YOLO (C++) |
| `mobilenet_v2.pt` | PyTorch (Python and C++) |
| `mobilenet_v2.tflite` | TF Lite (Python and C++) |
| `resnet18.onnx` | ONNX (Python and C++) |
| `imagenet_labels.txt` | PyTorch, TF Lite and ONNX |

A node without its model still runs, but only publishes empty results.
