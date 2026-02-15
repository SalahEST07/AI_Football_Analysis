from ultralytics import YOLO
import supervision as sv

model = YOLO("yolov8n.pt")


def detect_objects(frame):
    results = model(frame)[0]

    detections = sv.Detections.from_ultralytics(results)

    return detections
