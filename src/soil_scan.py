"""Soil scan: photo input, running the pre-trained soil image module, and showing the reading."""
import base64
import sys
import tempfile
from pathlib import Path

import streamlit as st

MODEL_DIR = Path(__file__).resolve().parent / "soil_model"
MODEL_PATH = MODEL_DIR / "production_stack.joblib"


@st.cache_resource(show_spinner="Loading the soil model (first run only)...")
def load_predictor():
    sys.path.insert(0, str(MODEL_DIR))  # the image module uses flat imports
    from predict_api import SoilPredictor
    return SoilPredictor(model_path=MODEL_PATH)


def read_soil(image):
    """Run the NPK model on an uploaded/camera image. Returns the predictor's result dict."""
    if not MODEL_PATH.exists():  # the image model is kept out of the public repo
        return {"status": "error", "message": "The soil photo reader is unavailable: copy the soil image "
                "model into src/soil_model/. You can still chat with AgriBot."}
    suffix = Path(image.name).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(image.getvalue())
        path = Path(f.name)
    try:
        return load_predictor().predict_image(path)
    finally:
        path.unlink(missing_ok=True)


def scan_context(result):
    """Shape the scan result the way the chat engine expects it."""
    levels = {k: v["level"] for k, v in result["results"].items()}
    return {**levels, **result["soil_profile"], "qc": "; ".join(result["qc_flags"])}


def photo_input():
    """Camera / upload tabs. Returns the chosen image, or None."""
    st.subheader("1. Show me your soil")
    st.caption("Spread dry soil on white paper, in daylight, with no shadows. Fill most of the frame.")
    tab_cam, tab_up = st.tabs(["📷 Take a photo", "📁 Upload a photo"])
    with tab_cam:
        camera = st.camera_input("Take a photo", label_visibility="collapsed")
    with tab_up:
        upload = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "heic", "webp"],
                                  label_visibility="collapsed")
    return camera or upload


def show_reading(result):
    """The isolated soil preview, N/P/K levels with confidence, and photo-quality warnings."""
    col_img, col_npk = st.columns([1, 1])
    with col_img:
        st.image(base64.b64decode(result["isolated_preview_base64"]),
                 caption="Soil area the model read", width="stretch")
    with col_npk:
        for key, name in (("N", "Nitrogen"), ("P", "Phosphorus"), ("K", "Potassium")):
            r = result["results"][key]
            st.metric(name, r["label"])
            st.caption(f"Model confidence: {r['confidence']:.0%}")
    if result["qc_flags"]:
        st.warning("Photo check: " + "; ".join(result["qc_flags"]))
