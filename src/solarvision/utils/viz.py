import cv2

def draw_contours(bgr, contours, color=(0,220,0), thickness=2):
    o = bgr.copy()
    for c in contours:
        cv2.drawContours(o, [c], -1, color, thickness)
    return o
