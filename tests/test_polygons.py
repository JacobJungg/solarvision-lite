import numpy as np, cv2
from src.solarvision.postprocess.polygons import rectangularity

def test_rectangularity_square():
    cnt = np.array([[[0,0]],[[10,0]],[[10,10]],[[0,10]]], dtype=np.int32)
    r = rectangularity(cnt)
    assert 0.95 <= r <= 1.05
