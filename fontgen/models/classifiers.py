"""Классификаторы: МСП и CNN символов (49 визуальных классов), CNN гарнитур (5 категорий).

Все модели возвращают логиты.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from fontgen.data.charsets import CATEGORIES, N_VISUAL_CLASSES

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}


class MLPClassifier(nn.Module):
    """Вход 32×32 → вектор 1024 → скрытые слои → 49 логитов."""

    def __init__(self, in_size: int = 32, hidden: tuple[int, ...] = (512, 256), activation: str = "relu",
                 dropout: float = 0.3, batchnorm: bool = False, n_classes: int = N_VISUAL_CLASSES):
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        d = in_size * in_size
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(ACTIVATIONS[activation]())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))


class CharCNN(nn.Module):
    """Conv(32)→Conv(64)→Conv(128)→Conv(256), каждый блок Conv3×3–BN–ReLU–MaxPool; GAP → Dropout → Linear(49)."""

    def __init__(self, in_ch: int = 1, widths: tuple[int, ...] = (32, 64, 128, 256), dropout: float = 0.3,
                 n_classes: int = N_VISUAL_CLASSES):
        super().__init__()
        blocks, c = [], in_ch
        for w in widths:
            blocks.append(conv_block(c, w))
            c = w
        self.features_net = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c, n_classes)
        self.feature_dim = c

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Предпоследний слой (после GAP) — для FID и t-SNE."""
        return self.pool(self.features_net(x)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(self.features(x)))


class TypefaceCNN(CharCNN):
    """Классификатор гарнитур: 8 букв шрифта как 8 каналов → 5 категорий."""

    def __init__(self, in_ch: int = 8, widths: tuple[int, ...] = (32, 64, 128, 256), dropout: float = 0.3):
        super().__init__(in_ch=in_ch, widths=widths, dropout=dropout, n_classes=len(CATEGORIES))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
