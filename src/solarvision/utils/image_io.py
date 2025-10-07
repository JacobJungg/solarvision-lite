import cv2, numpy as np

def read_image_bytes(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
