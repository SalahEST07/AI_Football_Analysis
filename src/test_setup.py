import cv2
import torch
from ultralytics import YOLO

print("OpenCV:", cv2.__version__)
print("PyTorch:", torch.__version__)

model = YOLO("yolov8n.pt")
print("YOLO loaded successfully!")
