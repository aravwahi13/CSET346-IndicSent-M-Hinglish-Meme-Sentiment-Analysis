"""Small classifier heads for cached multimodal features."""

import torch
from torch import nn


class LinearHead(nn.Module):
    def __init__(self, input_size, num_classes=3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 256), nn.ReLU(), nn.Dropout(0.25), nn.Linear(256, num_classes)
        )

    def forward(self, values):
        return self.layers(values)


class ConcatHead(nn.Module):
    def __init__(self, text_size, image_size=512, num_classes=3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(text_size + image_size, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, num_classes)
        )

    def forward(self, text, image):
        return self.layers(torch.cat([text, image], dim=1))


class AttentionHead(nn.Module):
    def __init__(self, text_size, image_size=512, num_classes=3):
        super().__init__()
        self.text_projection = nn.Linear(text_size, 256)
        self.image_projection = nn.Linear(image_size, 256)
        self.attention = nn.MultiheadAttention(256, num_heads=4, batch_first=True)
        self.classifier = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, text_tokens, image_regions):
        queries = self.text_projection(text_tokens)
        regions = self.image_projection(image_regions)
        attended, _ = self.attention(queries, regions, regions)
        return self.classifier(attended.mean(dim=1))
