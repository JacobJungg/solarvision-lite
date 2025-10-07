import cv2, numpy as np
try:
    import onnxruntime as ort
except Exception:
    ort = None

def _letterbox(bgr, S=1024):
    h,w = bgr.shape[:2]
    s = S / max(h,w)
    nh,nw = int(round(h*s)), int(round(w*s))
    resized = cv2.resize(bgr, (nw,nh), cv2.INTER_AREA)
    canvas = np.zeros((S,S,3), np.uint8)
    top,left = (S-nh)//2, (S-nw)//2
    canvas[top:top+nh, left:left+nw] = resized
    x = (cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0).transpose(2,0,1)[None,...]
    return x,(S,top,left,nh,nw,h,w)

def detect_roofs_onnx(bgr, model_path, min_area=900, rect_min=0.78, k=5, thr=0.5):
    if ort is None:
        return []
    x, meta = _letterbox(bgr)
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    prob = sess.run(None, {sess.get_inputs()[0].name: x})[0].squeeze()
    if prob.ndim == 3: prob = prob[0]
    S,top,left,nh,nw,h,w = meta
    mask = np.zeros((S,S), np.float32); mask[top:top+nh, left:left+nw] = prob[:nh,:nw]
    mask = cv2.resize(mask, (w,h), cv2.INTER_LINEAR)
    mask_bin = (mask >= thr).astype(np.uint8)*255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(k,k))
    clean = cv2.morphologyEx(mask_bin, cv2.MORPH_OPEN, kernel,1)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel,1)
    contours,_ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    keep=[]
    for c in contours:
        area=float(cv2.contourArea(c))
        if area<min_area: continue
        rect=cv2.minAreaRect(c)
        if rect[1][0]==0 or rect[1][1]==0: continue
        box=cv2.boxPoints(rect); box=np.intp(box)
        rect_area=max(1.0, cv2.contourArea(box))
        rectangularity=area/rect_area
        if rectangularity<rect_min: continue
        keep.append((c,area,rectangularity))
    return keep
