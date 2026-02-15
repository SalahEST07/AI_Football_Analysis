import cv2
import numpy as np

def homography_transform(points, H):
    pts = np.array(points, dtype="float32").reshape(-1,1,2)
    mapped = cv2.perspectiveTransform(pts, H)
    return mapped
