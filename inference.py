import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
import time

# ---------------------------------------------------------
# Load Model ONCE (Important for performance)
# ---------------------------------------------------------
MODEL_PATH = "model/best.pt"
model = YOLO(MODEL_PATH)

CLASS_NAMES = model.names


def predict(image_file, conf_threshold=0.50):
    """
    image_file: file-like object (Flask request.files['image'])
    conf_threshold: minimum confidence score

    Returns:
        annotated_image_bytes
        detection_results (list of dict)
    """

    # -----------------------------------------------------
    # Read Image Safely
    # -----------------------------------------------------
    image_bytes = np.frombuffer(image_file.read(), np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Invalid image file")

    original_image = image.copy()

    # -----------------------------------------------------
    # Run Inference
    # -----------------------------------------------------
    start_time = time.time()
    results = model(image, conf=conf_threshold)[0]
    inference_time = round(time.time() - start_time, 4)

    # -----------------------------------------------------
    # If No Detections
    # -----------------------------------------------------
    if results.boxes is None or len(results.boxes) == 0:
        _, buffer = cv2.imencode(".jpg", original_image)
        return buffer.tobytes(), {
            "detections": [],
            "inference_time": inference_time,
            "class_counts": {}
        }

    # -----------------------------------------------------
    # Convert to Supervision Detections
    # -----------------------------------------------------
    detections = sv.Detections(
        xyxy=results.boxes.xyxy.cpu().numpy(),
        confidence=results.boxes.conf.cpu().numpy(),
        class_id=results.boxes.cls.cpu().numpy().astype(int)
    )

    # -----------------------------------------------------
    # Annotators (Strong visible boxes)
    # -----------------------------------------------------
    box_annotator = sv.BoxAnnotator(thickness=3)

    label_annotator = sv.LabelAnnotator(
        text_scale=0.6,
        text_thickness=2,
        text_padding=5
    )

    # Draw Boxes
    annotated_image = box_annotator.annotate(
        scene=original_image.copy(),
        detections=detections
    )

    # Create Labels
    labels = [
        f"{CLASS_NAMES[class_id]} {confidence:.2f}"
        for class_id, confidence
        in zip(detections.class_id, detections.confidence)
    ]

    # Draw Labels
    annotated_image = label_annotator.annotate(
        scene=annotated_image,
        detections=detections,
        labels=labels
    )

    # -----------------------------------------------------
    # Encode Annotated Image
    # -----------------------------------------------------
    _, buffer = cv2.imencode(".jpg", annotated_image)

    # -----------------------------------------------------
    # Prepare Structured Output
    # -----------------------------------------------------
    detection_results = []
    class_counts = {}

    for box, conf, cls in zip(
        detections.xyxy,
        detections.confidence,
        detections.class_id
    ):
        class_name = CLASS_NAMES[cls]

        detection_results.append({
            "class_name": class_name,
            "confidence": float(round(conf, 4)),
            "bbox_xyxy": [float(x) for x in box]
        })

        # Count classes
        if class_name in class_counts:
            class_counts[class_name] += 1
        else:
            class_counts[class_name] = 1

    return buffer.tobytes(), {
        "detections": detection_results,
        "inference_time": inference_time,
        "class_counts": class_counts
    }