"""Train frozen-feature classifier heads and save test predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from config import CHECKPOINTS_DIR, CLASS_NAMES, FEATURES_DIR, RESULTS_DIR
from src.models import AttentionHead, ConcatHead, LinearHead
from src.utils import get_device, set_seed


LABEL_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}


def load_features(model_name, split):
    path = FEATURES_DIR / model_name.replace("/", "_") / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run src/features.py first.")
    return np.load(path, allow_pickle=True)


def make_loader(data, mode, batch_size, shuffle):
    labels = torch.tensor([LABEL_TO_ID[value] for value in data["labels"]], dtype=torch.long)
    if mode == "text": values = [torch.tensor(data["text_pooled"], dtype=torch.float32)]
    elif mode == "image": values = [torch.tensor(data["image_pooled"], dtype=torch.float32)]
    elif mode == "concat": values = [torch.tensor(data["text_pooled"], dtype=torch.float32), torch.tensor(data["image_pooled"], dtype=torch.float32)]
    else: values = [torch.tensor(data["text_tokens"], dtype=torch.float32), torch.tensor(data["image_regions"], dtype=torch.float32)]
    return DataLoader(TensorDataset(*values, labels), batch_size=batch_size, shuffle=shuffle)


def make_model(mode, text_size):
    if mode in {"text", "image"}: return LinearHead(text_size if mode == "text" else 512)
    if mode == "concat": return ConcatHead(text_size)
    return AttentionHead(text_size)


def predict(model, loader, device):
    model.eval(); all_true = []; all_prob = []
    with torch.no_grad():
        for batch in loader:
            values, labels = batch[:-1], batch[-1].to(device)
            logits = model(*[value.to(device) for value in values])
            all_true.extend(labels.cpu().tolist()); all_prob.extend(torch.softmax(logits, 1).cpu().tolist())
    probabilities = np.array(all_prob); predictions = probabilities.argmax(1)
    return np.array(all_true), predictions, probabilities


def shuffled_image_score(model, data, mode, batch_size, device):
    """Test whether an attention head changes when visual regions are mismatched."""
    if mode != "attention":
        return None
    shuffled = {key: data[key].copy() for key in data.files}
    shuffled["image_regions"] = shuffled["image_regions"][np.random.permutation(len(shuffled["image_regions"]))]
    truth, prediction, _ = predict(model, make_loader(shuffled, mode, batch_size, False), device)
    return f1_score(truth, prediction, average="macro")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["text", "image", "concat", "attention"], required=True)
    parser.add_argument("--text_model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args(); set_seed(args.seed); device = get_device()
    train, val, test = [load_features(args.text_model, split) for split in ["train", "val", "test"]]
    text_size = train["text_pooled"].shape[1]; model = make_model(args.mode, text_size).to(device)
    train_loader = make_loader(train, args.mode, args.batch_size, True)
    val_loader = make_loader(val, args.mode, args.batch_size, False)
    test_loader = make_loader(test, args.mode, args.batch_size, False)
    labels = np.array([LABEL_TO_ID[value] for value in train["labels"]]); counts = np.bincount(labels, minlength=3)
    weights = torch.tensor(len(labels) / (3 * counts), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights); best_score = -1; patience = 0
    CHECKPOINTS_DIR.mkdir(exist_ok=True); stem = f"{args.mode}_{args.text_model.replace('/', '_')}_seed{args.seed}"
    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            values, target = batch[:-1], batch[-1].to(device); optimizer.zero_grad()
            loss = loss_fn(model(*[value.to(device) for value in values]), target); loss.backward(); optimizer.step()
        truth, prediction, _ = predict(model, val_loader, device); score = f1_score(truth, prediction, average="macro")
        print(f"epoch {epoch + 1}: validation macro-F1 {score:.4f}")
        if score > best_score:
            best_score = score; patience = 0
            torch.save({"state_dict": model.state_dict(), "mode": args.mode, "text_model": args.text_model,
                        "text_size": text_size, "class_names": CLASS_NAMES}, CHECKPOINTS_DIR / f"{stem}.pt")
        else:
            patience += 1
            if patience >= 5: break
    checkpoint = torch.load(CHECKPOINTS_DIR / f"{stem}.pt", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    truth, prediction, probabilities = predict(model, test_loader, device)
    metrics = {"accuracy": accuracy_score(truth, prediction), "macro_f1": f1_score(truth, prediction, average="macro"), "seed": args.seed}
    shuffled_score = shuffled_image_score(model, test, args.mode, args.batch_size, device)
    if shuffled_score is not None:
        metrics["shuffled_image_macro_f1"] = shuffled_score
    RESULTS_DIR.mkdir(exist_ok=True); (RESULTS_DIR / "logs").mkdir(exist_ok=True)
    (RESULTS_DIR / "logs" / f"{stem}.json").write_text(json.dumps(metrics, indent=2))
    frame = pd.DataFrame({"id": test["ids"], "true_label": [CLASS_NAMES[i] for i in truth], "predicted_label": [CLASS_NAMES[i] for i in prediction]})
    for index, name in enumerate(CLASS_NAMES): frame[f"prob_{name.lower()}"] = probabilities[:, index]
    for key, output_name in [("texts", "text"), ("image_paths", "image_path")]:
        if key in test.files:
            frame[output_name] = test[key]
    frame.to_csv(RESULTS_DIR / f"predictions_{stem}.csv", index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__": main()
