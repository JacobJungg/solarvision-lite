import cv2, numpy as np

def contour_area_pixels(cnt): 
    return float(cv2.contourArea(cnt))

def rectangularity(cnt):
    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect); box = np.intp(box)
    rect_area = max(1.0, cv2.contourArea(box))
    return contour_area_pixels(cnt) / rect_area
