"""Memory-bounded joint Integrated Gradients for one complete participant."""

from __future__ import annotations

import torch


class SubjectIG:
    """Keep the subject-wide hierarchy while differentiating CNN chunks."""

    def __init__(self, model: torch.nn.Module, batch: dict, chunk_size: int = 4) -> None:
        """Cache original CNN features for one held-out participant."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if batch["num_subjects"] != 1:
            raise ValueError("Joint IG requires exactly one participant per batch")
        self.model = model
        self.images = batch["packed_images"]
        self.scalars = batch["packed_scalars"]
        self.groups = batch["observation_group_index"]
        self.chunk_size = chunk_size
        with torch.no_grad():
            self.features = self.encode(self.images)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode all maps in bounded CNN chunks."""
        return torch.cat([self.model.backbone(part) for part in images.split(self.chunk_size)])

    def score(self, features: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """Return the participant-level positive-class logit."""
        observations = self.model.projector(torch.cat((features, self.model.scalar_encoder(scalars)), dim=-1))
        count = int(self.groups.max()) + 1
        pooled = observations.new_zeros(count, observations.shape[-1]).index_add(0, self.groups, observations)
        pooled = pooled / torch.bincount(self.groups, minlength=count).to(observations.dtype)[:, None]
        subject, _ = self.model.aggregator(pooled[None], torch.ones(1, count, dtype=torch.bool, device=pooled.device))
        return self.model.subject_head(subject).reshape(())

    def gradients(self, images: torch.Tensor, scalars: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the exact chain rule through the shared CNN and scalar branch."""
        with torch.no_grad():
            features = self.encode(images)
        features = features.detach().requires_grad_(True)
        scalars = scalars.detach().requires_grad_(True)
        logit = self.score(features, scalars)
        feature_grad, scalar_grad = torch.autograd.grad(logit, (features, scalars))
        image_parts = []
        for start in range(0, len(images), self.chunk_size):
            chunk = images[start:start + self.chunk_size].detach().requires_grad_(True)
            encoded = self.model.backbone(chunk)
            image_grad, = torch.autograd.grad(encoded, chunk,
                                               grad_outputs=feature_grad[start:start + len(chunk)])
            image_parts.append(image_grad.detach())
        return torch.cat(image_parts), scalar_grad.detach()

    def joint_ig(self, blank: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Integrate map and scalar gradients along one shared trapezoidal path."""
        if steps < 1:
            raise ValueError("IG steps must be positive")
        image_base = blank.expand_as(self.images)
        scalar_base = torch.zeros_like(self.scalars)
        image_delta = self.images - image_base
        scalar_delta = self.scalars - scalar_base
        image_total = torch.zeros_like(self.images)
        scalar_total = torch.zeros_like(self.scalars)
        for position in range(steps + 1):
            alpha = position / steps
            image_grad, scalar_grad = self.gradients(image_base + alpha * image_delta,
                                                     scalar_base + alpha * scalar_delta)
            weight = (0.5 if position in (0, steps) else 1.0) / steps
            image_total.add_(image_grad, alpha=weight)
            scalar_total.add_(scalar_grad, alpha=weight)
        image_ig = image_total * image_delta
        scalar_ig = scalar_total * scalar_delta
        with torch.no_grad():
            original = float(self.score(self.features, self.scalars))
            baseline = float(self.score(self.encode(image_base), scalar_base))
        attribution_sum = float(image_ig.sum()) + float(scalar_ig.sum())
        difference = original - baseline
        report = {"mode": "joint", "target": "positive_logit", "steps": steps,
                  "logit": original, "baseline_logit": baseline,
                  "output_difference": difference, "attribution_sum": attribution_sum,
                  "residual": attribution_sum - difference}
        return image_ig, scalar_ig, report
