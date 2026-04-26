import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from data.dataset import build_transform
from inference import load_detector, predict_pil, predict_video
from utils.config import load_config, resolve_device
from utils.face import FaceProcessor
from utils.video import is_video, read_sampled_frames


@st.cache_resource
def load_resources(config_path: str, checkpoint_path: str):
    cfg = load_config(config_path)
    device = resolve_device(cfg["project"]["device"])
    model = load_detector(cfg, checkpoint_path, device)
    transform = build_transform(cfg["data"]["image_size"], train=False)
    face_processor = FaceProcessor(cfg["data"]["face_detector"], cfg["data"]["face_margin"], cfg["data"]["image_size"])
    return cfg, device, model, transform, face_processor


st.set_page_config(page_title="Deepfake Detector", layout="wide")
st.title("AI-Based Deepfake Detection with Explainable Analysis")
st.caption("Face-focused EfficientNet-B0 with spatial, frequency, artifact, and temporal modeling.")

config_path = st.sidebar.text_input("Config path", "config.yaml")
checkpoint_path = st.sidebar.text_input("Checkpoint path", "checkpoints/best_model.pt")
uploaded = st.file_uploader("Upload an image or video", type=["jpg", "jpeg", "png", "mp4", "avi", "mov", "mkv"])

if uploaded and st.button("Analyze"):
    cfg, device, model, transform, face_processor = load_resources(config_path, checkpoint_path)
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    if is_video(tmp_path):
        frames = read_sampled_frames(tmp_path, max_frames=cfg["data"]["sequence_length"])
        result = predict_video(model, frames, face_processor, transform, device, cfg["model"]["use_temporal"])
        st.video(tmp_path)
    else:
        image = Image.open(tmp_path).convert("RGB")
        result = predict_pil(model, image, face_processor, transform, device)
        st.image(image, caption="Uploaded image", use_container_width=True)
        st.image(result["face"], caption="Face crop used for classification", use_container_width=False)

    prob_real = result["prob_real"]
    label = "REAL" if prob_real >= cfg["evaluation"]["threshold"] else "FAKE"
    st.metric("Prediction", label)
    st.progress(prob_real, text=f"Real confidence: {prob_real:.3f}")
    st.progress(1 - prob_real, text=f"Fake confidence: {1 - prob_real:.3f}")
    st.json(result)
