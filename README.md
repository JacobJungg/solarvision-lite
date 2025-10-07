# SolarVision Lite 🔆 — Rooftop Detection & Solar Suitability

Upload a satellite image → detect rooftops (classical CV by default, ONNX if available) → view overlays + scores.

## Quickstart
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Optional: add an ML model
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python scripts/export_model.py  # creates models/roof_seg.onnx
```

## Repo structure
- `src/solarvision/*` modular pipeline (detectors, scoring, utils)
- `app.py` Streamlit UI
- `tests/*` basic unit tests
- `scripts/*` helpers (export ONNX, run local)
- `data/demo/*` sample images
