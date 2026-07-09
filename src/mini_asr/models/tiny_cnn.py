"""Tiny CNN keyword classifier for mel spectrogram features."""

from __future__ import annotations

import torch
from torch import nn


class TinyCNNKeywordClassifier(nn.Module):
    """A small CNN for classifying short spoken keywords.

    Input shape:
        [batch_size, n_mels, target_frames]

    Output shape:
        [batch_size, num_classes]
    """

    def __init__(self, num_classes: int, input_channels: int = 1) -> None:
        super().__init__()

        if num_classes <= 0:
            raise ValueError("num_classes must be a positive integer.")

        self.num_classes = num_classes

        # A mel spectrogram is treated like a small 2D image:
        # height is mel frequency bands, width is time frames.
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            # Adaptive pooling keeps the classifier simple even if feature
            # dimensions change later.
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return raw class scores for each keyword."""

        if features.ndim == 3:
            # Dataset items batch to [batch_size, n_mels, target_frames].
            # CNN layers expect [batch_size, channels, height, width].
            features = features.unsqueeze(1)
        elif features.ndim != 4:
            raise ValueError(
                "Expected input shape [batch_size, n_mels, target_frames] "
                "or [batch_size, 1, n_mels, target_frames]."
            )

        if features.shape[1] != 1:
            raise ValueError(
                f"Expected 1 input channel, got {features.shape[1]} channels."
            )

        # CNN filters learn local time-frequency patterns such as short bursts,
        # harmonics, or transitions in the mel spectrogram.
        hidden = self.features(features.float())
        hidden = torch.flatten(hidden, start_dim=1)

        # Logits are raw class scores before softmax. Training losses such as
        # CrossEntropyLoss expect logits, so this model does not apply softmax.
        logits = self.classifier(hidden)
        return logits
