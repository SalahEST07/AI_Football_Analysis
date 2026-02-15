import cv2
import os

def extract_frames(video_path, output_dir, frame_skip=5):
    """
    Extract frames from video.

    frame_skip = save 1 frame every N frames
    """

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        if frame_count % frame_skip == 0:
            frame_name = os.path.join(
                output_dir,
                f"frame_{saved_count:04d}.jpg"
            )
            cv2.imwrite(frame_name, frame)
            saved_count += 1

        frame_count += 1

    cap.release()

    print(f"✅ Extracted {saved_count} frames")
