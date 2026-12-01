"""Reusable LIME text explanation and hand-written ResNet Grad-CAM."""

import time
import numpy as np
import torch
from lime.lime_text import LimeTextExplainer


def explain_words(predict_proba, text, class_names, samples=200):
    """Explain a classifier that accepts a list of captions and returns probabilities."""
    start = time.perf_counter()
    explainer = LimeTextExplainer(class_names=class_names, split_expression=r"\s+")
    label = int(np.argmax(predict_proba([text])[0]))
    explanation = explainer.explain_instance(text, predict_proba, labels=[label], num_samples=samples)
    return explanation.as_list(label=label), time.perf_counter() - start


class GradCam:
    def __init__(self, model, layer):
        self.model = model; self.activations = None; self.gradients = None
        layer.register_forward_hook(self._forward); layer.register_full_backward_hook(self._backward)

    def _forward(self, module, inputs, output): self.activations = output.detach()
    def _backward(self, module, grad_input, grad_output): self.gradients = grad_output[0].detach()

    def __call__(self, image, class_index=None):
        self.model.zero_grad(); logits = self.model(image)
        if class_index is None: class_index = int(logits.argmax(1).item())
        logits[:, class_index].backward(); weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        heatmap = torch.relu((weights * self.activations).sum(1, keepdim=True))
        heatmap = torch.nn.functional.interpolate(heatmap, image.shape[-2:], mode="bilinear", align_corners=False)
        heatmap = heatmap.squeeze().cpu().numpy(); return heatmap / (heatmap.max() + 1e-8)
