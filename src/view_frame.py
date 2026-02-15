import cv2

img = cv2.imread("data/frames/frame_0000.jpg")

cv2.imshow("Frame", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
