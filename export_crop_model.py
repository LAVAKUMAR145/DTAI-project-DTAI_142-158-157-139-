from pathlib import Path
import json
import torch
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "backend" / "models" / "disease_model.pth"
OUT = ROOT / "backend" / "models" / "crop_classifier.onnx"
LABELS = ROOT / "backend" / "models" / "crop_classes.json"

checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
classes = checkpoint["classes"]

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(checkpoint["state_dict"])
model.eval()

dummy = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy,
    str(OUT),
    input_names=["image"],
    output_names=["logits"],
    opset_version=17
)

LABELS.write_text(json.dumps(classes, indent=2), encoding="utf-8")

print("ONNX model saved:", OUT)
print("Labels saved:", LABELS)
print("Classes:", len(classes))
