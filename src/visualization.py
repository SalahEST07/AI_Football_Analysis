import cv2

def draw(frame, tracked_objects):
    for obj in tracked_objects:
        x1,y1,x2,y2,id = obj
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(frame,f"ID:{id}",(x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),2)
    return frame
