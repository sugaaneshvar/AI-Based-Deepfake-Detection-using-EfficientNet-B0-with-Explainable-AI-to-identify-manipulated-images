from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import torch
from PIL import Image

from src.data import build_transforms
from src.face_utils import FaceExtractor
from src.gradcam import GradCAM
from src.model import DeepfakeNet
from src.utils import read_video_frames, sample_frames


CHECKPOINT_PATH = "artifacts/deepfake_detector.pth"
device = "cuda" if torch.cuda.is_available() else "cpu"
model = None
cam_engine = None
face_extractor = FaceExtractor()


def get_model():
    global model, cam_engine
    if model is None:
        if not Path(CHECKPOINT_PATH).exists():
            raise FileNotFoundError(f"Checkpoint not found at {CHECKPOINT_PATH}")
        model = DeepfakeNet().to(device)
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
        model.eval()
        cam_engine = GradCAM(model)
    return model, cam_engine


def predict_image_ui(image: Image.Image):
    if image is None:
        return None, {"FAKE": 0.0, "REAL": 0.0}, "Please upload an image first."

    model, cam = get_model()
    face_result = face_extractor.extract_largest_face(image.convert("RGB"))
    tf = build_transforms(train=False, use_face_crop=False)
    x = tf(face_result.image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        real_score = torch.sigmoid(logits).item()
    fake_score = 1 - real_score
    label = "REAL" if real_score >= 0.5 else "FAKE"

    heatmap = cam.generate(x).numpy()
    image_np = np.array(face_result.image.resize((224, 224))).astype(np.float32) / 255.0
    overlay = np.clip(0.5 * image_np + 0.5 * np.array(matplotlib.colormaps["jet"](heatmap))[..., :3], 0, 1)

    face_note = "Face detected" if face_result.face_found else "No face detected, used full image"
    return overlay, {"FAKE": float(fake_score), "REAL": float(real_score)}, f"Prediction: {label} | {face_note}"


def predict_video_ui(video_path: str):
    if not video_path:
        return {"FAKE": 0.0, "REAL": 0.0}, "Please upload a video first."

    model, _ = get_model()
    tf = build_transforms(train=False, use_face_crop=False)
    frames = sample_frames(read_video_frames(video_path), max_frames=12)
    if not frames:
        return {"error": 1.0}, "Could not read frames from video."

    scores = []
    faces_found = 0
    for frame in frames:
        image = Image.fromarray(frame)
        face_result = face_extractor.extract_largest_face(image)
        if face_result.face_found:
            faces_found += 1
        x = tf(face_result.image).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            scores.append(torch.sigmoid(logits).item())

    real_score = float(np.mean(scores))
    fake_score = 1 - real_score
    label = "REAL" if real_score >= 0.5 else "FAKE"
    return {"FAKE": fake_score, "REAL": real_score}, f"Prediction: {label} | Frames used: {len(frames)} | Frames with face: {faces_found}"


with gr.Blocks(title="AI-Based Deepfake Detection") as demo:
    gr.Markdown("# AI-Based Deepfake Detection in Images and Videos")
    gr.Markdown("Face-focused EfficientNet-B0 detection with Grad-CAM explainable analysis.")

    with gr.Tab("Image"):
        image_input = gr.Image(type="pil", label="Upload Image")
        image_btn = gr.Button("Analyze Image")
        image_overlay = gr.Image(label="Grad-CAM Overlay")
        image_scores = gr.Label(label="Scores")
        image_text = gr.Textbox(label="Result")
        image_btn.click(predict_image_ui, inputs=image_input, outputs=[image_overlay, image_scores, image_text])

    with gr.Tab("Video"):
        video_input = gr.Video(label="Upload Video")
        video_btn = gr.Button("Analyze Video")
        video_scores = gr.Label(label="Scores")
        video_text = gr.Textbox(label="Result")
        video_btn.click(predict_video_ui, inputs=video_input, outputs=[video_scores, video_text])


if __name__ == "__main__":
    demo.launch()
