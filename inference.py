import argparse
from pathlib import Path

import torch
from PIL import Image

from data.dataset import build_transform
from models.deepfake_model import build_model
from utils.config import ensure_dir, load_config, resolve_device
from utils.face import FaceProcessor
from utils.video import is_video, read_sampled_frames


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", default="outputs")
    return parser.parse_args()


def load_detector(cfg, checkpoint, device):
    model = build_model(cfg).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()
    return model


def predict_pil(model, image, face_processor, tf, device):
    crop = face_processor.crop_largest_face(image)
    x = tf(crop.image).unsqueeze(0).to(device)
    with torch.no_grad():
        prob_real = torch.sigmoid(model(x)).item()
    return {"prob_real": prob_real, "prob_fake": 1 - prob_real, "face_found": crop.found, "face": crop.image}


def predict_video(model, frames, face_processor, tf, device, use_temporal: bool):
    crops = [face_processor.crop_largest_face(Image.fromarray(frame)) for frame in frames]
    tensors = [tf(crop.image) for crop in crops]
    if not tensors:
        raise ValueError("No readable frames were found in the input video.")
    with torch.no_grad():
        if use_temporal:
            x = torch.stack(tensors).unsqueeze(0).to(device)
            prob_real = torch.sigmoid(model(x)).item()
        else:
            x = torch.stack(tensors).to(device)
            prob_real = float(torch.sigmoid(model(x)).mean().item())
    return {
        "prob_real": prob_real,
        "prob_fake": 1 - prob_real,
        "frames": len(frames),
        "faces": sum(int(crop.found) for crop in crops),
    }


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = resolve_device(cfg["project"]["device"])
    ensure_dir(args.output_dir)
    model = load_detector(cfg, args.checkpoint, device)
    tf = build_transform(cfg["data"]["image_size"], train=False)
    face_processor = FaceProcessor(cfg["data"]["face_detector"], cfg["data"]["face_margin"], cfg["data"]["image_size"])

    if is_video(args.input):
        frames = read_sampled_frames(args.input, max_frames=cfg["data"]["sequence_length"])
        result = predict_video(model, frames, face_processor, tf, device, cfg["model"]["use_temporal"])
        prob_real = result["prob_real"]
        print({"label": "REAL" if prob_real >= 0.5 else "FAKE", **result})
    else:
        result = predict_pil(model, Image.open(args.input).convert("RGB"), face_processor, tf, device)
        prob_real = result["prob_real"]
        print({"label": "REAL" if prob_real >= 0.5 else "FAKE", "prob_real": prob_real, "prob_fake": 1 - prob_real, "face_found": result["face_found"]})


if __name__ == "__main__":
    main()
