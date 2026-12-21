import torch
from torch import nn


class AudioClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 50,
        channels: tuple[int, ...] = (32, 64, 128),
        dropout: float = 0.3,
        kernel_size: int = 3,
    ):
        super().__init__()

        def block(
            in_channels: int,
            out_channels: int,
        ) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=kernel_size // 2,
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        layers = []
        in_channels = 1

        for out_channels in channels:
            layers.append(block(in_channels, out_channels))
            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x
