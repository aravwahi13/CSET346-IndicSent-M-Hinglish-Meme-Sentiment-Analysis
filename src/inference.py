"""Load a trained frozen-feature head and run one local prediction."""

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

# Import project settings before Transformers so local model-cache environment
# variables are available even when this module is used outside Streamlit.
from config import CLASS_NAMES, MAX_TEXT_LENGTH, MODEL_CACHE_DIR
from transformers import AutoModel, AutoTokenizer

from src.explain import explain_words
from src.models import AttentionHead, ConcatHead, LinearHead
from src.utils import get_device


class Predictor:
    def __init__(self, checkpoint_path):
        self.device = get_device()
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.mode = checkpoint["mode"]
        self.class_names = checkpoint.get("class_names", CLASS_NAMES)
        text_size = checkpoint["text_size"]
        if self.mode == "text":
            self.head = LinearHead(text_size)
        elif self.mode == "image":
            self.head = LinearHead(512)
        elif self.mode == "concat":
            self.head = ConcatHead(text_size)
        else:
            self.head = AttentionHead(text_size)
        self.head.load_state_dict(checkpoint["state_dict"])
        self.head.to(self.device).eval()
        self.tokenizer = None
        self.text_model = None
        if self.mode != "image":
            model_id = checkpoint["text_model"]
            snapshots = MODEL_CACHE_DIR / f"models--{model_id.replace('/', '--')}" / "snapshots"
            local_snapshots = sorted(snapshots.iterdir()) if snapshots.exists() else []
            source = local_snapshots[-1] if local_snapshots else model_id
            offline = bool(local_snapshots)
            self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=offline)
            self.text_model = AutoModel.from_pretrained(source, local_files_only=offline).to(self.device).eval()
        self.resnet = None
        if self.mode != "text":
            self.resnet = resnet18(weights=ResNet18_Weights.DEFAULT).to(self.device).eval()
            self.backbone = torch.nn.Sequential(*list(self.resnet.children())[:-2])
        self.transform = v2.Compose([
            v2.Resize((224, 224)), v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=ResNet18_Weights.DEFAULT.transforms().mean, std=ResNet18_Weights.DEFAULT.transforms().std),
        ])

    def _text_features(self, text):
        tokens = self.tokenizer(text, max_length=MAX_TEXT_LENGTH, truncation=True, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            hidden = self.text_model(input_ids=tokens["input_ids"].to(self.device), attention_mask=tokens["attention_mask"].to(self.device)).last_hidden_state
        return hidden, hidden[:, 0]

    def _image_features(self, image, gradients=False):
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        if gradients:
            return self.backbone(tensor)
        with torch.no_grad():
            return self.backbone(tensor)

    def _logits(self, image, text, gradients=False):
        hidden = pooled = None
        if self.mode != "image":
            hidden, pooled = self._text_features(text)
        regions = image_features = None
        if self.mode != "text":
            regions = self._image_features(image, gradients)
            image_features = regions.mean(dim=(2, 3))
        if self.mode == "text": return self.head(pooled)
        if self.mode == "image": return self.head(image_features)
        if self.mode == "concat": return self.head(pooled, image_features)
        return self.head(hidden, regions.flatten(2).transpose(1, 2))

    def predict(self, image, text):
        with torch.no_grad():
            probabilities = torch.softmax(self._logits(image, text), dim=1).squeeze(0).cpu().numpy()
        return probabilities

    def word_weights(self, image, text, samples=200):
        if self.mode == "image":
            return [], 0.0
        def probability(captions):
            return np.array([self.predict(image, caption) for caption in captions])
        return explain_words(probability, text, self.class_names, samples=samples)

    def heatmap(self, image, text):
        if self.mode == "text":
            return None
        activations = []
        gradients = []
        forward = self.resnet.layer4.register_forward_hook(lambda module, inputs, output: activations.append(output))
        backward = self.resnet.layer4.register_full_backward_hook(lambda module, grad_input, grad_output: gradients.append(grad_output[0]))
        try:
            self.head.zero_grad()
            logits = self._logits(image, text, gradients=True)
            logits[:, int(logits.argmax(1).item())].backward()
            weights = gradients[0].mean(dim=(2, 3), keepdim=True)
            values = torch.relu((weights * activations[0]).sum(dim=1, keepdim=True))
            values = torch.nn.functional.interpolate(values, (224, 224), mode="bilinear", align_corners=False)
            heatmap = values.squeeze().detach().cpu().numpy()
            return heatmap / (heatmap.max() + 1e-8)
        finally:
            forward.remove(); backward.remove()


def overlay_heatmap(image, heatmap):
    """Return a black-blue-white Grad-CAM overlay as a PIL image."""
    if heatmap is None:
        return None
    import matplotlib.cm as cm
    base = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255
    colour = cm.get_cmap("Blues_r")(heatmap)[..., :3]
    return Image.fromarray(np.uint8(np.clip(0.55 * base + 0.45 * colour, 0, 1) * 255))
