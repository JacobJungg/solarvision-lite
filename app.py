import streamlit as st
import numpy as np
import cv2
import pandas as pd
from pathlib import Path

from src.solarvision.detectors.classical import detect_roofs_classical
from src.solarvision.detectors.onnx_infer import detect_roofs_onnx
from src.solarvision.scoring.suitability import simple_suitability

st.set_page_config(page_title="SolarVision Lite", layout="wide")
st.title("🔆 SolarVision Lite — Rooftop Finder")

uploaded = st.file_uploader("Upload satellite/overhead image (PNG/JPG)", ["png","jpg","jpeg"])
use_ml = st.checkbox("Use ONNX model if available", True)
compute_scores = st.checkbox("Compute simple solar suitability", True)

MIN_AREA = st.sidebar.slider("Min roof area (px)", 400, 4000, 900, 50)
RECT_MIN = st.sidebar.slider("Min rectangularity", 0.60, 1.00, 0.78, 0.01)
DARK_THR = st.sidebar.slider("Shade threshold", 10, 80, 40, 1)
KERNEL = st.sidebar.slider("Postproc kernel", 3, 11, 5, 1)

MODEL_PATH = Path("models/roof_seg.onnx")

def preprocess(bgr, max_side=1600):
    h, w = bgr.shape[:2]
    s = max_side / max(h,w) if max(h,w) > max_side else 1.0
    return cv2.resize(bgr, (int(w*s), int(h*s)), cv2.INTER_AREA) if s < 1 else bgr

if uploaded:
    bgr = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        st.error("Could not read image.")
        st.stop()
    bgr = preprocess(bgr)

    if use_ml and MODEL_PATH.exists():
        polys = detect_roofs_onnx(bgr, str(MODEL_PATH), min_area=MIN_AREA, rect_min=RECT_MIN, k=KERNEL)
        mode = "ML (ONNX)"
    else:
        polys = detect_roofs_classical(bgr, min_area=MIN_AREA, rect_min=RECT_MIN, k=KERNEL)
        mode = "Classical CV"

    overlay = bgr.copy()
    rows = []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    for i,(cnt, area, rect) in enumerate(sorted(polys, key=lambda t: t[1], reverse=True), 1):
        cv2.drawContours(overlay, [cnt], -1, (0,220,0), 2)

        if compute_scores:
            region_mask = np.zeros_like(gray, np.uint8)
            cv2.drawContours(region_mask, [cnt], -1, 255, thickness=cv2.FILLED)
            vals = gray[region_mask==255]
            shade = float((vals < DARK_THR).mean()) if vals.size else 0.0
            score, label = simple_suitability(area, rect, shade)
        else:
            shade, score, label = np.nan, np.nan, "—"

        rows.append(dict(rank=i, area_px=int(area), rectangularity=round(rect,3),
                         shade_frac=(None if np.isnan(shade) else round(shade,3)),
                         score=(None if np.isnan(score) else round(score,3)),
                         decision=label))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Detections — {mode}")
        st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption=f"Found {len(rows)} roofs")
    with c2:
        st.subheader("Detections table")
        st.dataframe(pd.DataFrame(rows))
else:
    st.info("⬆️ Upload an image to begin. (Optional) Put an ONNX model at `models/roof_seg.onnx`.")
