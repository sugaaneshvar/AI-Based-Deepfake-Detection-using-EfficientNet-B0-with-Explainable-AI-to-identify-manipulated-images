import argparse
from collections import deque

import cv2
import numpy as np
import torch
from PIL import Image

from data.dataset import build_transform
from inference import load_detector
from utils.config import load_config, resolve_device
from utils.face import FaceProcessor


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--smooth_window", type=int, default=12)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = resolve_device(cfg["project"]["device"])
    model = load_detector(cfg, args.checkpoint, device)
    transform = build_transform(cfg["data"]["image_size"], train=False)
    face_processor = FaceProcessor(cfg["data"]["face_detector"], cfg["data"]["face_margin"], cfg["data"]["image_size"])
    scores = deque(maxlen=args.smooth_window)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    print("Press Q to quit webcam detection.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        crop = face_processor.crop_largest_face(Image.fromarray(rgb))
        x = transform(crop.image).unsqueeze(0).to(device)
        with torch.no_grad():
            prob_real = torch.sigmoid(model(x)).item()
        scores.append(prob_real)
        smooth_real = float(np.mean(scores))
        label = "REAL" if smooth_real >= 0.5 else "FAKE"
        color = (0, 180, 0) if label == "REAL" else (0, 0, 255)

        if crop.box is not None:
            x1, y1, x2, y2 = crop.box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} | Real: {smooth_real:.2f} Fake: {1 - smooth_real:.2f}"
        cv2.putText(frame, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Deepfake Webcam Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
