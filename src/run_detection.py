import cv2
from detection import detect_objects

# Define class names mapping
CLASS_NAMES = {
    0: "Person",
    32: "Sports Ball"
}

# load one frame
frame = cv2.imread("data/frames/frame_0000.jpg")

detections = detect_objects(frame)

# draw detections
for det in detections:
    x1, y1, x2, y2 = det["bbox"]

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Get class ID and map to readable name
    cls_id = det["class"]
    label = CLASS_NAMES.get(cls_id, str(cls_id))
    
    cv2.putText(frame, label, (x1, y1 - 10),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.5, (0,255,0), 2)

cv2.imshow("Detection", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()