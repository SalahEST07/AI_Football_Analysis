from video_processing import extract_frames

VIDEO_PATH = "data/videos/match.mp4"
OUTPUT_DIR = "data/frames"

extract_frames(VIDEO_PATH, OUTPUT_DIR, frame_skip=5)
