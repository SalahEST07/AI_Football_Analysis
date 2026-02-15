import cv2
import numpy as np

from detection import detect_objects
from tracking import track_objects
from team_classification import (
    extract_dominant_color,
    classify_teams
)

VIDEO_PATH = "data/videos/match.mp4"

cap = cv2.VideoCapture(VIDEO_PATH)

player_colors = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    detections = detect_objects(frame)
    tracked = track_objects(detections)

    current_players = []
    boxes = []
    ids = []

    # extract player crops
    for bbox, tracker_id in zip(tracked.xyxy, tracked.tracker_id):

        if tracker_id is None:
            continue

        x1, y1, x2, y2 = map(int, bbox)

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        color = extract_dominant_color(crop)

        current_players.append(color)
        boxes.append((x1,y1,x2,y2))
        ids.append(tracker_id)

    # classify teams if enough players
    if len(current_players) >= 2:
        labels = classify_teams(current_players)

        for (x1,y1,x2,y2), tid, team in zip(boxes, ids, labels):

            if team == 0:
                color = (255, 0, 0)   # blue
                team_name = "Team A"
            else:
                color = (0, 0, 255)   # red
                team_name = "Team B"

            cv2.rectangle(frame, (x1,y1), (x2,y2),
                          color, 2)

            cv2.putText(frame,
                        f"{team_name} | ID {tid}",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2)

    cv2.imshow("Team Classification", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
