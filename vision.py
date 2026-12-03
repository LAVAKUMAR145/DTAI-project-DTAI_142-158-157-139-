
from pathlib import Path
import os
import gc
import json

import numpy as np
import onnxruntime as ort
from PIL import Image

from .advisor import _translate_payload


BASE = Path(__file__).resolve().parents[1]

PEST_PATH = BASE / os.getenv(
    "PEST_ONNX_PATH",
    "models/pest_best.onnx"
)

CROP_PATH = BASE / "models" / "crop_classifier.onnx"
CROP_CLASSES_PATH = BASE / "models" / "crop_classes.json"

IMAGE_SIZE = 320
CROP_SIZE = 224

CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 10

CLASS_NAMES = [
    "Aphids",
    "Cutworms",
    "Leafminers",
    "Red-Melon-Beetle",
    "Whiteflies"
]

_pest_session = None
_crop_session = None
_crop_classes = None


def get_session():
    global _pest_session

    if _pest_session is None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        _pest_session = ort.InferenceSession(
            str(PEST_PATH),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

    return _pest_session


def get_crop_session():
    global _crop_session, _crop_classes

    if _crop_session is None:
        if not CROP_PATH.exists():
            raise FileNotFoundError("Crop ONNX model not found.")

        if not CROP_CLASSES_PATH.exists():
            raise FileNotFoundError("Crop class labels not found.")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        _crop_session = ort.InferenceSession(
            str(CROP_PATH),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

        with open(CROP_CLASSES_PATH, encoding="utf-8") as f:
            _crop_classes = json.load(f)

        if len(_crop_classes) != 38:
            raise ValueError("Expected 38 crop model classes.")

    return _crop_session


def classify_crop(image):
    try:
        session = get_crop_session()

        image = image.convert("RGB").resize(
            (CROP_SIZE, CROP_SIZE),
            Image.Resampling.BILINEAR
        )

        array = np.asarray(image, dtype=np.float32) / 255.0

        mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        )

        std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        )

        array = (array - mean) / std
        array = np.transpose(array, (2, 0, 1))
        array = np.expand_dims(array, axis=0).astype(np.float32)

        input_name = session.get_inputs()[0].name

        logits = session.run(
            None,
            {input_name: array}
        )[0][0]

        # Convert logits into probabilities.
        logits = logits - np.max(logits)
        probabilities = np.exp(logits)
        probabilities /= np.sum(probabilities)

        # Combine probabilities belonging to the same crop.
        crop_scores = {}

        for class_name, probability in zip(
            _crop_classes, probabilities
        ):
            crop_name = class_name.split("___")[0]

            crop_scores[crop_name] = (
                crop_scores.get(crop_name, 0.0)
                + float(probability)
            )

        best_crop = max(
            crop_scores,
            key=crop_scores.get
        )

        display_names = {
            "Corn_(maize)": "Corn",
            "Pepper,_bell": "Bell pepper",
            "Cherry_(including_sour)": "Cherry"
        }

        crop_display = display_names.get(
            best_crop,
            best_crop.replace("_", " ")
        )

        return {
            "status": "prediction",
            "crop": crop_display,
            "confidence": round(
                crop_scores[best_crop], 4
            ),
            "message": "Crop identification completed."
        }

    except Exception as exc:
        return {
            "status": "error",
            "crop": None,
            "confidence": None,
            "message": str(exc)
        }


def classify_disease(image):
    return {
        "status": "temporarily_disabled",
        "prediction": None,
        "confidence": None,
        "message": "Disease detection is temporarily disabled."
    }


def calculate_iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    intersection = (
        np.maximum(0, x2 - x1) *
        np.maximum(0, y2 - y1)
    )

    area1 = (
        (box[2] - box[0]) *
        (box[3] - box[1])
    )

    area2 = (
        (boxes[:, 2] - boxes[:, 0]) *
        (boxes[:, 3] - boxes[:, 1])
    )

    return intersection / (
        area1 + area2 - intersection + 1e-6
    )


def detect_pests(image):
    if not PEST_PATH.exists():
        return {
            "status": "model_not_configured",
            "detections": [],
            "message": "ONNX pest model file not found."
        }

    try:
        session = get_session()

        original_width, original_height = image.size

        image = image.convert("RGB")

        scale = min(
            IMAGE_SIZE / original_width,
            IMAGE_SIZE / original_height
        )

        new_width = round(original_width * scale)
        new_height = round(original_height * scale)

        resized = image.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR
        )

        pad_x = (IMAGE_SIZE - new_width) // 2
        pad_y = (IMAGE_SIZE - new_height) // 2

        canvas = Image.new(
            "RGB",
            (IMAGE_SIZE, IMAGE_SIZE),
            (114, 114, 114)
        )

        canvas.paste(resized, (pad_x, pad_y))

        array = np.asarray(canvas, dtype=np.float32) / 255.0
        array = np.transpose(array, (2, 0, 1))
        array = np.expand_dims(array, axis=0)

        input_name = session.get_inputs()[0].name

        output = session.run(
            None,
            {input_name: array}
        )[0]

        predictions = output[0].T

        boxes = predictions[:, :4]
        scores = predictions[:, 4:]

        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)

        valid = confidences >= CONFIDENCE_THRESHOLD

        boxes = boxes[valid]
        confidences = confidences[valid]
        class_ids = class_ids[valid]

        if len(boxes) == 0:
            return {
                "status": "prediction",
                "detections": []
            }

        x_center = boxes[:, 0]
        y_center = boxes[:, 1]
        widths = boxes[:, 2]
        heights = boxes[:, 3]

        boxes = np.column_stack([
            x_center - widths / 2,
            y_center - heights / 2,
            x_center + widths / 2,
            y_center + heights / 2
        ])

        selected = []

        for class_id in np.unique(class_ids):
            indices = np.where(class_ids == class_id)[0]

            indices = indices[
                np.argsort(confidences[indices])[::-1]
            ]

            while len(indices) > 0:
                current = indices[0]
                selected.append(current)

                if len(indices) == 1:
                    break

                remaining = indices[1:]

                ious = calculate_iou(
                    boxes[current],
                    boxes[remaining]
                )

                indices = remaining[
                    ious <= IOU_THRESHOLD
                ]

        selected = sorted(
            selected,
            key=lambda i: confidences[i],
            reverse=True
        )[:MAX_DETECTIONS]

        detections = []

        for index in selected:
            x1, y1, x2, y2 = boxes[index]

            x1 = (x1 - pad_x) / scale
            y1 = (y1 - pad_y) / scale
            x2 = (x2 - pad_x) / scale
            y2 = (y2 - pad_y) / scale

            x1 = np.clip(x1, 0, original_width)
            y1 = np.clip(y1, 0, original_height)
            x2 = np.clip(x2, 0, original_width)
            y2 = np.clip(y2, 0, original_height)

            detections.append({
                "label": CLASS_NAMES[int(class_ids[index])],
                "confidence": round(
                    float(confidences[index]), 4
                ),
                "box_xyxy": [
                    round(float(x1), 1),
                    round(float(y1), 1),
                    round(float(x2), 1),
                    round(float(y2), 1)
                ]
            })

        del output, predictions, array
        gc.collect()

        return {
            "status": "prediction",
            "detections": detections
        }

    except Exception as exc:
        gc.collect()

        return {
            "status": "error",
            "detections": [],
            "message": str(exc)
        }


def analyze_image(image, language="English"):

    crop_identification = classify_crop(image)
    disease = classify_disease(image)
    pests = detect_pests(image)

    result = {
        "image_size": {
            "width": image.width,
            "height": image.height
        },
        "crop_identification": crop_identification,
        "disease": disease,
        "pests": pests,
        "safety_note": (
            "AI results are screening support, not a confirmed diagnosis. "
            "Do not apply pesticides based only on this result."
        )
    }

    if language != "English":
        original_statuses = {
            "crop_status": result["crop_identification"]["status"],
            "disease_status": result["disease"]["status"],
            "pest_status": result["pests"]["status"]
        }

        translated = _translate_payload(result, language)

        translated["crop_identification"]["status"] = (
            original_statuses["crop_status"]
        )

        translated["disease"]["status"] = (
            original_statuses["disease_status"]
        )

        translated["pests"]["status"] = (
            original_statuses["pest_status"]
        )

        result = translated

    return result
