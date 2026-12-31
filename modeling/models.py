"""Shared hierarchical subject-level model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import torch
from torch import nn

from . import IMAGE_CHANNELS, SCALAR_FEATURES


@dataclass(frozen=True)
class ModelConfig:
    """Store encoder, aggregation and classifier settings."""
    model_name: str = "cnn"
    input_mode: str = "multimodal"
    aggregation: str = "gated_attention"
    scalar_hidden_dim: int = 16
    observation_dim: int = 128
    attention_dim: int = 32
    cnn_width: int = 32
    dropout: float = 0.3
    image_channels: int = IMAGE_CHANNELS
    classifier_hidden_dim: int = 0
    map_channels: str = "all"
    num_classes: int = 1  # 1 preserves the existing single-logit binary model

    def serializable(self):
        """Convert settings to a checkpoint-compatible dictionary."""
        value = asdict(self)
        if self.num_classes == 1:value.pop("num_classes")
        # Preserve the identity of checkpoints created by the CNN-only research entry.
        value.update(pretrained=False, weights_path=None, freeze_backbone=False)
        if self.map_channels == "all":value.pop("map_channels")
        if self.classifier_hidden_dim == 0:value.pop("classifier_hidden_dim")
        return value


class GatedAttention(nn.Module):
    """Learn normalized weights over valid content vectors."""
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        """Create value, gate and score projections for content attention."""
        super().__init__()
        self.value = nn.Linear(input_dim, hidden_dim)
        self.gate = nn.Linear(input_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mask missing contents and return a weighted subject vector."""
        if (~mask).all(1).any():
            raise ValueError("Every subject must contain a valid content group")
        scores = self.score(torch.tanh(self.value(x)) * torch.sigmoid(self.gate(x))).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1).masked_fill(~mask, 0.0)
        return torch.sum(x * weights.unsqueeze(-1), dim=1), weights


class UnifiedSubjectModel(nn.Module):
    """Encode recordings, aggregate contents and predict one participant."""
    def __init__(self, config: ModelConfig) -> None:
        """Build the CNN map branch, scalar branch and classifier."""
        super().__init__()
        if config.input_mode not in {"multimodal", "image", "scalar"}:
            raise ValueError("Invalid input mode")
        if config.aggregation != "gated_attention":
            raise ValueError("Only gated attention is supported")
        if config.model_name != "cnn":
            raise ValueError("Only the CNN encoder is supported")
        if config.image_channels not in (1,2,3,4):
            raise ValueError("This model requires one to four image channels")
        if not isinstance(config.num_classes, int) or config.num_classes < 1:
            raise ValueError("num_classes must be a positive integer (1 for binary logits)")
        self.config = config
        self.backbone: nn.Module | None = None
        image_dim = 0
        if config.input_mode != "scalar":
            w = config.cnn_width
            def block(a, b):
                """Build one convolution and pooling stage."""
                return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))
            backbone = nn.Sequential(block(config.image_channels, w), block(w, 2*w), block(2*w, 4*w), block(4*w, 4*w), nn.AdaptiveAvgPool2d(1), nn.Flatten())
            image_dim = 4*w
            self.backbone = backbone
        self.scalar_encoder: nn.Module | None = None
        scalar_dim = 0
        if config.input_mode != "image":
            scalar_dim = config.scalar_hidden_dim
            self.scalar_encoder = nn.Sequential(nn.Linear(len(SCALAR_FEATURES), scalar_dim), nn.LayerNorm(scalar_dim), nn.ReLU(), nn.Dropout(config.dropout))
        self.projector = nn.Sequential(nn.Linear(image_dim + scalar_dim, config.observation_dim), nn.LayerNorm(config.observation_dim), nn.ReLU(), nn.Dropout(config.dropout))
        self.aggregator = GatedAttention(config.observation_dim, config.attention_dim)
        head_dim = config.observation_dim
        if config.classifier_hidden_dim < 0:
            raise ValueError("classifier_hidden_dim must be nonnegative")
        if config.classifier_hidden_dim:
            self.subject_head = nn.Sequential(
                nn.LayerNorm(head_dim), nn.Linear(head_dim, config.classifier_hidden_dim),
                nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(config.classifier_hidden_dim, config.num_classes))
        else:
            self.subject_head = nn.Sequential(nn.LayerNorm(head_dim), nn.Dropout(config.dropout), nn.Linear(head_dim, config.num_classes))

    def forward(self, images: torch.Tensor, scalars: torch.Tensor, segment_mask: torch.Tensor, group_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the hierarchy on padded recordings using validity masks."""
        b, g, s = segment_mask.shape
        valid = segment_mask.reshape(-1)
        if not valid.any(): raise ValueError("Batch has no observations")
        parts = []
        if self.backbone is not None:
            flat_images = images.reshape(b*g*s, *images.shape[-3:])[valid]
            parts.append(self.backbone(flat_images))
        if self.scalar_encoder is not None:
            parts.append(self.scalar_encoder(scalars.reshape(b*g*s, -1)[valid]))
        valid_embedding = self.projector(torch.cat(parts, dim=-1))
        observations = valid_embedding.new_zeros((b*g*s, self.config.observation_dim))
        observations[valid] = valid_embedding
        observations = observations.reshape(b, g, s, -1)
        segment_weight = segment_mask.to(observations.dtype).unsqueeze(-1)
        groups = (observations * segment_weight).sum(2) / segment_weight.sum(2).clamp_min(1.0)
        subject, weights = self.aggregator(groups, group_mask)
        return self.subject_head(subject).squeeze(-1), weights


    def forward_packed(
        self,
        images: torch.Tensor,
        scalars: torch.Tensor,
        observation_group_index: torch.Tensor,
        group_subject_index: torch.Tensor,
        group_position: torch.Tensor,
        num_subjects: int,
        max_groups: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the same hierarchy on compact unpadded observations."""
        if not len(observation_group_index) or not len(group_subject_index):
            raise ValueError("Packed batch has no observations or content groups")
        parts = []
        if self.backbone is not None:
            parts.append(self.backbone(images))
        if self.scalar_encoder is not None:
            parts.append(self.scalar_encoder(scalars))
        observations = self.projector(torch.cat(parts, dim=-1))
        group_count = len(group_subject_index)
        groups = observations.new_zeros((group_count, self.config.observation_dim))
        groups.index_add_(0, observation_group_index, observations)
        counts = torch.bincount(observation_group_index, minlength=group_count).to(observations.dtype)
        groups = groups / counts.clamp_min(1).unsqueeze(-1)
        mask = torch.zeros((num_subjects, max_groups), dtype=torch.bool, device=groups.device)
        mask[group_subject_index, group_position] = True
        padded = groups.new_zeros((num_subjects, max_groups, self.config.observation_dim))
        padded[group_subject_index, group_position] = groups
        subject, weights = self.aggregator(padded, mask)
        return self.subject_head(subject).squeeze(-1), weights


def make_optimizer(model: UnifiedSubjectModel, backbone_lr: float, heads_lr: float, weight_decay: float):
    """Assign separate learning rates to the backbone and other layers."""
    heads = list(model.scalar_encoder.parameters()) if model.scalar_encoder is not None else []
    heads += list(model.projector.parameters()) + list(model.subject_head.parameters())
    heads += list(model.aggregator.parameters())
    groups = [{"params": heads, "lr": heads_lr}]
    if model.backbone is not None:
        groups.insert(0, {"params": model.backbone.parameters(), "lr": backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)
