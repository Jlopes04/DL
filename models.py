"""Neural network architectures for Part 2 (and reusable encoders for Part 3).

Strict compliance with project rules: plain PyTorch only (no numpy, no pretrained models).
"""

import torch
import torch.nn as nn


ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "leaky_relu": lambda: nn.LeakyReLU(0.1),
    "tanh": nn.Tanh,
}


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key not in ACTIVATIONS:
        raise ValueError(f"Unsupported activation '{name}'. Choose from {list(ACTIVATIONS)}.")
    return ACTIVATIONS[key]()


class LinearClassifier(nn.Module):
    """Multinomial logistic regression (an MLP with zero hidden layers)."""

    def __init__(self, input_dim: int = 3 * 64 * 64, num_classes: int = 10):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(1))


class MLP(nn.Module):
    """Configurable Multi-Layer Perceptron for flattened image classification.

    Args:
        input_dim: Flattened input dimension (3 * 64 * 64 = 12288).
        num_classes: Number of output classes (10).
        depth: Number of hidden layers (ignored if `hidden_dims` is explicitly given).
        width: Width of each hidden layer (ignored if `hidden_dims` is explicitly given).
        hidden_dims: Optional explicit list/tuple of hidden layer widths.
        activation: Activation function name ("relu", "gelu", "silu", "leaky_relu", "tanh").
        dropout: Dropout probability applied after each hidden activation.
        norm: Optional normalization after each hidden linear layer: None, "batchnorm", or "layernorm".
    """

    def __init__(
        self,
        input_dim: int = 3 * 64 * 64,
        num_classes: int = 10,
        depth: int = 2,
        width: int = 512,
        hidden_dims=None,
        activation: str = "gelu",
        dropout: float = 0.3,
        norm=None,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [width] * depth
        else:
            hidden_dims = list(hidden_dims)

        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.activation_name = activation
        self.dropout_p = dropout
        self.norm_type = norm

        layers = []
        in_dim = input_dim
        self.first_linear = None

        for idx, h_dim in enumerate(hidden_dims):
            linear = nn.Linear(in_dim, h_dim)
            if idx == 0:
                self.first_linear = linear
            layers.append(linear)
            if norm == "batchnorm":
                layers.append(nn.BatchNorm1d(h_dim))
            elif norm == "layernorm":
                layers.append(nn.LayerNorm(h_dim))
            elif norm is not None:
                raise ValueError(f"Unsupported norm '{norm}'. Use None, 'batchnorm', or 'layernorm'.")
            layers.append(_make_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_dim, num_classes)
        if self.first_linear is None:
            self.first_linear = self.classifier
        self.feature_dim = in_dim

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the last hidden representation (useful as an image encoder in Part 3)."""
        return self.backbone(x.flatten(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class SmallCNN(nn.Module):
    """Compact CNN with 3x3 convolutions, BatchNorm, ReLU, MaxPool, and Global Average Pooling.

    Using Global Average Pooling (GAP) makes the representation approximately translation
    invariant (connecting directly to Question 1.1) while keeping the parameter count
    significantly smaller than an MLP operating on flattened 64x64 RGB images.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        channels=(32, 64, 128, 256),
        blocks_per_stage: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        stages = []
        c_in = in_channels
        for c_out in channels:
            stage_layers = []
            for b in range(blocks_per_stage):
                stage_layers.extend([
                    nn.Conv2d(c_in if b == 0 else c_out, c_out, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(c_out),
                    nn.ReLU(inplace=True),
                ])
            stage_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            stages.append(nn.Sequential(*stage_layers))
            c_in = c_out

        self.features = nn.Sequential(*stages)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.classifier = nn.Linear(c_in, num_classes)
        self.feature_dim = c_in

    def extract_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """Return spatial feature grid (B, C, H', W') before global average pooling."""
        return self.features(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return pooled feature vector (B, C) after global average pooling."""
        return self.gap(self.features(x)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.extract_features(x)
        return self.classifier(self.dropout(feat))
