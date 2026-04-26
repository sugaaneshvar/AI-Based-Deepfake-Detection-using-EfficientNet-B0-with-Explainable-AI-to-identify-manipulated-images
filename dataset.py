import csv
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transform(image_size: int, train: bool):
    ops = [transforms.Resize((image_size, image_size))]
    if train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(8),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12),
            ]
        )
    ops.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(ops)


class DeepfakeFrameDataset(Dataset):
    def __init__(self, manifest: str, image_size: int = 224, train: bool = False):
        self.rows = self._read_manifest(manifest)
        self.transform = build_transform(image_size, train=train)

    def _read_manifest(self, manifest: str):
        with open(manifest, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"Manifest is empty: {manifest}")
        return rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        image = Image.open(row["path"]).convert("RGB")
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return {
            "image": self.transform(image),
            "label": label,
            "path": row["path"],
            "video_id": row.get("video_id", Path(row["path"]).stem),
            "frame_idx": int(row.get("frame_idx", idx)),
        }


class DeepfakeSequenceDataset(Dataset):
    def __init__(self, manifest: str, image_size: int = 224, sequence_length: int = 8, train: bool = False):
        self.frame_dataset = DeepfakeFrameDataset(manifest, image_size=image_size, train=train)
        grouped = defaultdict(list)
        for row in self.frame_dataset.rows:
            grouped[row.get("video_id", Path(row["path"]).stem)].append(row)
        self.groups = []
        for video_id, rows in grouped.items():
            rows = sorted(rows, key=lambda r: int(r.get("frame_idx", 0)))
            self.groups.append((video_id, rows))
        self.sequence_length = sequence_length
        self.transform = build_transform(image_size, train=train)

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, idx: int):
        video_id, rows = self.groups[idx]
        if len(rows) >= self.sequence_length:
            indices = torch.linspace(0, len(rows) - 1, self.sequence_length).long().tolist()
            rows = [rows[i] for i in indices]
        else:
            rows = rows + [rows[-1]] * (self.sequence_length - len(rows))
        frames = [self.transform(Image.open(row["path"]).convert("RGB")) for row in rows]
        label = torch.tensor(float(rows[0]["label"]), dtype=torch.float32)
        return {"image": torch.stack(frames), "label": label, "video_id": video_id, "path": rows[0]["path"]}
