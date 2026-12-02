import logging
import math

import torch
import torch.nn as nn

from . import vit


logger = logging.getLogger(__name__)


class LowRankResidualHead(nn.Module):
    def __init__(self, feature_dim: int, rank: int = 64, num_classes: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.down = nn.Linear(feature_dim, rank, bias=False)
        self.out = nn.Linear(rank, num_classes)

    def forward(self, z):
        return self.out(self.down(self.norm(z.float())))


class RACE(nn.Module):
    """Frozen ViT-B/16, a supervised base head and Gaussian-routed residual experts."""

    def __init__(
        self,
        *,
        num_classes=2,
        pretrained=True,
        backbone_name="vit_base_patch16_224",
        race_rank=16,
        race_online_rank=4,
        race_replay_dim=1536,
        race_alpha_init=0.2,
        race_route_min_count=2,
        race_route_variance_floor=1e-4,
    ):
        super().__init__()
        if backbone_name != "vit_base_patch16_224":
            raise ValueError("RACE uses the vit_base_patch16_224 backbone")
        self.num_classes = num_classes
        self.online_feature_dim = race_replay_dim
        self.rank = race_online_rank
        self.alpha_init = race_alpha_init
        self.route_min_count = race_route_min_count
        self.route_variance_floor = race_route_variance_floor
        self.route_stats = {}
        self.active_stage = 0

        self.backbone = vit.vit_base_patch16_224(pretrained=pretrained, num_classes=num_classes)
        self.backbone.requires_grad_(False)
        depth = len(self.backbone.blocks)
        self.feature_layers = sorted({math.ceil(depth * k / 4) - 1 for k in (1, 2, 3, 4)})
        self.feature_dim = len(self.feature_layers) * self.backbone.embed_dim
        if not 0 < self.online_feature_dim <= self.feature_dim:
            raise ValueError(f"race_replay_dim must be in 1..{self.feature_dim}")
        if min(self.rank, race_rank) <= 0:
            raise ValueError("Base and online head ranks must be positive")

        self.base_head = LowRankResidualHead(self.feature_dim, race_rank, num_classes)
        self.residual_heads = nn.ModuleList()
        self.residual_alphas = nn.ParameterList()
        self.register_buffer(
            "online_feature_indices", torch.empty(0, dtype=torch.long), persistent=False
        )
        logger.info(
            "RACE ViT blocks %s | base features=%s | online features=%s",
            [layer + 1 for layer in self.feature_layers],
            self.feature_dim,
            self.online_feature_dim,
        )

    def extract_z(self, inputs):
        x = self.backbone.tokens(inputs)
        features = []
        for layer, block in enumerate(self.backbone.blocks):
            x = block(x)
            if layer in self.feature_layers:
                features.append(x[:, 0])
        return torch.cat(features, dim=1).float()

    def extract_base_and_online_z(self, inputs: torch.Tensor):
        raw_z = self.extract_z(inputs)
        return raw_z, self.online_features_from_raw(raw_z)

    def online_features_from_raw(self, raw_features: torch.Tensor) -> torch.Tensor:
        indices = self.online_feature_indices
        if int(indices.numel()) != int(self.online_feature_dim):
            # Before the base head is trained or when a legacy base checkpoint
            # is loaded, use a deterministic temporary subset until the trainer
            # finalizes head-weight selection.
            indices = torch.linspace(
                0,
                raw_features.size(1) - 1,
                steps=self.online_feature_dim,
                device=raw_features.device,
                dtype=torch.long,
            )
        else:
            indices = indices.to(raw_features.device)
        return raw_features.index_select(1, indices)

    def set_online_feature_indices(self, indices: torch.Tensor):
        indices = indices.detach().to(
            device=self.online_feature_indices.device,
            dtype=torch.long,
        )
        if indices.dim() != 1:
            raise ValueError("RACE online feature indices must be a 1D tensor")
        if int(indices.numel()) != int(self.online_feature_dim):
            raise ValueError(
                f"RACE expected {self.online_feature_dim} selected features, got {indices.numel()}"
            )
        if int(indices.min().item()) < 0 or int(indices.max().item()) >= self.feature_dim:
            raise ValueError(f"RACE selected feature indices must be in [0, {self.feature_dim})")
        self.online_feature_indices = indices

    def add_residual_head(self):
        head = LowRankResidualHead(self.online_feature_dim, self.rank, self.num_classes)
        if (
            self.online_feature_dim == self.feature_dim
            and self.rank == self.base_head.down.out_features
        ):
            head.load_state_dict(self.base_head.state_dict())
        with torch.no_grad():
            head.out.weight.zero_()
            head.out.bias.zero_()
        self.residual_heads.requires_grad_(False)
        self.residual_alphas.requires_grad_(False)
        self.base_head.requires_grad_(False)
        device = self.base_head.down.weight.device
        self.residual_heads.append(head.to(device))
        # The published optimizer updates each scalar alpha on CPU.
        self.residual_alphas.append(
            nn.Parameter(torch.tensor(self.alpha_init, dtype=torch.float32))
        )
        self.active_stage = len(self.residual_heads)
        return head

    def current_head(self):
        return self.residual_heads[self.active_stage - 1] if self.active_stage else self.base_head

    def current_alpha(self):
        return self.residual_alphas[self.active_stage - 1]

    def combined_logits_from_z(self, z, online_z, expert_id):
        base_logits = self.base_head(z)
        if expert_id == 0:
            return base_logits
        alpha = self.residual_alphas[expert_id - 1].to(dtype=base_logits.dtype)
        return base_logits + alpha * self.residual_heads[expert_id - 1](online_z)

    @staticmethod
    def _route_features(features):
        features = features.detach().float()
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-6)

    def update_route_stats(self, expert_id, features):
        features = self._route_features(features).cpu()
        if features.numel() == 0:
            return
        expert_id = int(expert_id)
        batch_count = int(features.size(0))
        batch_mean = features.mean(dim=0)
        centered = features - batch_mean
        batch_m2 = centered.pow(2).sum(dim=0)

        current = self.route_stats.get(expert_id)
        if current is None:
            self.route_stats[expert_id] = {
                "count": batch_count,
                "mean": batch_mean,
                "m2": batch_m2,
            }
            return

        count = int(current["count"])
        mean = current["mean"].float()
        m2 = current["m2"].float()
        total = count + batch_count
        delta = batch_mean - mean
        new_mean = mean + delta * (batch_count / total)
        new_m2 = m2 + batch_m2 + delta.pow(2) * (count * batch_count / total)
        self.route_stats[expert_id] = {
            "count": total,
            "mean": new_mean,
            "m2": new_m2,
        }

    def _route_experts(self, online_z):
        features = self._route_features(online_z)
        scores = features.new_full((features.size(0), len(self.residual_heads) + 1), -torch.inf)
        for expert_id, stats in self.route_stats.items():
            count = stats["count"]
            if count < self.route_min_count or expert_id >= scores.size(1):
                continue
            mean = stats["mean"].to(features)
            variance = (stats["m2"].to(features) / max(count - 1, 1)).clamp_min(
                self.route_variance_floor
            )
            scores[:, expert_id] = -0.5 * (
                ((features - mean).pow(2) / variance) + variance.log()
            ).mean(dim=1)

        missing = torch.isneginf(scores).all(dim=1)
        scores[missing, self.active_stage] = 0.0
        return scores.argmax(dim=1)

    def routed_logits(self, images):
        z, online_z = self.extract_base_and_online_z(images)
        base_logits = self.base_head(z)
        if not self.residual_heads:
            return base_logits, torch.zeros(z.size(0), device=z.device, dtype=torch.long)
        expert_ids = self._route_experts(online_z)
        logits = [base_logits]
        for head, alpha in zip(self.residual_heads, self.residual_alphas):
            logits.append(base_logits + alpha.to(dtype=base_logits.dtype) * head(online_z))
        stacked = torch.stack(logits, dim=1)
        return stacked[torch.arange(z.size(0), device=z.device), expert_ids], expert_ids

    def forward(self, images):
        logits, _ = self.routed_logits(images)
        return logits
