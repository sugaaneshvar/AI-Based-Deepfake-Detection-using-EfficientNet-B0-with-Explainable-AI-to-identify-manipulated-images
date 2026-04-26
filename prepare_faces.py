import argparse
import csv
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import ensure_dir
from utils.face import FaceProcessor
from utils.video import is_video, read_sampled_frames


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Folder with real/ and fake/ subfolders containing images/videos.")
    parser.add_argument("--output", default="data/processed/custom")
    parser.add_argument("--manifest", default="data/manifests/custom.csv")
    parser.add_argument("--dataset_name", default="custom")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max_frames", type=int, default=16)
    parser.add_argument("--detector", default="mtcnn")
    return parser.parse_args()


def iter_media(root: Path):
    for label_name, label in [("fake", 0), ("real", 1)]:
        folder = root / label_name
        for path in folder.rglob("*"):
            if path.is_file():
                yield path, label_name, label


def main():
    args = parse_args()
    source = Path(args.source)
    if not (source / "real").exists() or not (source / "fake").exists():
        raise FileNotFoundError(f"{source} must contain 'real' and 'fake' subfolders.")
    output = Path(args.output)
    manifest = Path(args.manifest)
    ensure_dir(output)
    ensure_dir(manifest.parent)
    face_processor = FaceProcessor(detector=args.detector)
    rows = []

    for path, label_name, label in tqdm(list(iter_media(source)), desc="Preparing faces"):
        video_id = path.stem
        frames = read_sampled_frames(str(path), args.max_frames) if is_video(path) else [Image.open(path).convert("RGB")]
        for frame_idx, frame in enumerate(frames):
            image = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
            crop = face_processor.crop_largest_face(image)
            out_dir = output / label_name
            ensure_dir(out_dir)
            out_path = out_dir / f"{video_id}_{frame_idx:05d}.png"
            crop.image.save(out_path)
            rows.append(
                {
                    "path": str(out_path),
                    "label": label,
                    "video_id": video_id,
                    "frame_idx": frame_idx,
                    "dataset": args.dataset_name,
                    "split": args.split,
                    "face_found": int(crop.found),
                }
            )

    if not rows:
        raise FileNotFoundError(f"No images or videos were found under {source}.")

    with open(manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} samples to {manifest}")


if __name__ == "__main__":
    main()
