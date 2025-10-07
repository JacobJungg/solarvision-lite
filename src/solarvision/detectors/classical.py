import cv2, numpy as np

def _veg_shadow_gray(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    green = cv2.inRange(hsv, (35,40,20), (85,255,255))
    hsv[...,1] = cv2.bitwise_and(s, cv2.bitwise_not(green))
    clahe = cv2.createCLAHE(2.0, (8,8))
    hsv[...,2] = clahe.apply(v)
    return cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2GRAY)

def detect_roofs_classical(bgr, min_area=900, rect_min=0.78, k=5):
    gray = _veg_shadow_gray(bgr)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 50, 130)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k,k))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, 2)
    filled = cv2.dilate(closed, kernel, 2)
    filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, kernel, 2)
    _, filled = cv2.threshold(filled, 0, 255, cv2.THRESH_BINARY)
    contours,_ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    keep = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < min_area: continue
        rect = cv2.minAreaRect(c)
        if rect[1][0] == 0 or rect[1][1] == 0: continue
        box = cv2.boxPoints(rect); box = np.intp(box)
        rect_area = max(1.0, cv2.contourArea(box))
        rectangularity = area / rect_area
        if rectangularity < rect_min: continue
        w,h = rect[1]
        if min(w,h)/max(w,h) < 0.15 and area > 4*min_area: continue
        keep.append((c, area, rectangularity))
    return keep
