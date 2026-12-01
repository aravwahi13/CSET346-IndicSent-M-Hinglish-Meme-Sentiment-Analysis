"""Cache frozen text and image features without keeping the dataset in memory."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import BATCH_SIZE, FEATURES_DIR, MAX_TEXT_LENGTH, NUM_WORKERS
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

from src.utils import get_device


class MemeDataset(Dataset):
    def __init__(self, frame, tokenizer, transform):
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        text = self.tokenizer(str(row.text), max_length=MAX_TEXT_LENGTH, truncation=True,
                              padding="max_length", return_tensors="pt")
        with Image.open(row.image_path) as image:
            image = self.transform(image.convert("RGB"))
        return {"id": str(row.id), "input_ids": text["input_ids"].squeeze(0),
                "attention_mask": text["attention_mask"].squeeze(0), "image": image,
                "label": str(row.label)}


def collate(items):
    return {key: torch.stack([item[key] for item in items]) if key not in {"id", "label"}
            else [item[key] for item in items] for key in items[0]}


def estimate_size(rows, hidden_size=768):
    """Estimate cached float16 features in GiB for one model and all splits."""
    values = rows * (hidden_size + MAX_TEXT_LENGTH * hidden_size + 512 + 49 * 512)
    return values * 2 / 1024**3


def cache_split(csv_path, text_model_name):
    frame = pd.read_csv(csv_path)
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(text_model_name)
    text_model = AutoModel.from_pretrained(text_model_name).to(device).eval()
    image_model = resnet18(weights=ResNet18_Weights.DEFAULT).to(device).eval()
    backbone = torch.nn.Sequential(*list(image_model.children())[:-2])
    transform = v2.Compose([v2.Resize((224, 224)), v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                            v2.Normalize(mean=ResNet18_Weights.DEFAULT.transforms().mean,
                                         std=ResNet18_Weights.DEFAULT.transforms().std)])
    loader = DataLoader(MemeDataset(frame, tokenizer, transform), batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate)
    outputs = {"ids": [], "labels": [], "texts": [], "image_paths": [], "text_pooled": [], "text_tokens": [], "image_pooled": [], "image_regions": []}
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Caching {Path(csv_path).stem}"):
            text = text_model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).last_hidden_state
            regions = backbone(batch["image"].to(device))
            outputs["ids"].extend(batch["id"])
            outputs["labels"].extend(batch["label"])
            outputs["text_pooled"].append(text[:, 0].cpu().half().numpy())
            outputs["text_tokens"].append(text.cpu().half().numpy())
            outputs["image_regions"].append(regions.flatten(2).transpose(1, 2).cpu().half().numpy())
            outputs["image_pooled"].append(regions.mean(dim=(2, 3)).cpu().half().numpy())
    safe_name = text_model_name.replace("/", "_")
    out_dir = FEATURES_DIR / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs["texts"] = frame["text"].astype(str).tolist()
    outputs["image_paths"] = frame["image_path"].astype(str).tolist()
    arrays = {key: np.concatenate(value) if isinstance(value, list) and key not in {"ids", "labels", "texts", "image_paths"} else np.array(value)
              for key, value in outputs.items()}
    np.savez_compressed(out_dir / f"{Path(csv_path).stem}.npz", **arrays)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text_model", required=True)
    parser.add_argument("--splits", nargs="+", default=["data/processed/train.csv", "data/processed/val.csv", "data/processed/test.csv"])
    parser.add_argument("--confirm_size", action="store_true")
    args = parser.parse_args()
    rows = sum(len(pd.read_csv(path)) for path in args.splits)
    print(f"Estimated cached feature size: {estimate_size(rows):.2f} GiB")
    if not args.confirm_size:
        print("Review the estimate, then rerun with --confirm_size to write cached features.")
        return
    for path in args.splits:
        cache_split(path, args.text_model)


if __name__ == "__main__":
    main()
