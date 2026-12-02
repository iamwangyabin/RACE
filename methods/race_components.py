"""Causal change detection and class-balanced feature replay for RACE."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch


def _cpu_float_matrix(value, *, columns: Optional[int] = None, name: str = "value"):
    tensor = torch.as_tensor(value).detach().to(device="cpu", dtype=torch.float32)
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be a rank-2 tensor, got shape {tuple(tensor.shape)}")
    if columns is not None and int(tensor.size(1)) != int(columns):
        raise ValueError(f"{name} must have {columns} columns, got {int(tensor.size(1))}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains non-finite values")
    return tensor.contiguous()


def _cpu_binary_labels(value, *, rows: Optional[int] = None):
    labels = torch.as_tensor(value).detach().to(device="cpu", dtype=torch.long).reshape(-1)
    if rows is not None and int(labels.numel()) != int(rows):
        raise ValueError(f"labels must have {rows} rows, got {int(labels.numel())}")
    if labels.numel() and not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("RACE components require binary labels in {0, 1}")
    return labels.contiguous()


@dataclass
class DiagonalMoments:
    count: int
    mean: torch.Tensor
    m2: torch.Tensor

    @classmethod
    def from_features(cls, features):
        mean = features.mean(dim=0)
        return cls(features.size(0), mean, (features - mean).square().sum(dim=0))

    def variance(self, floor):
        return (self.m2 / max(self.count - 1, 1)).clamp_min(floor)


def symmetric_diagonal_gaussian_kl(
    left: DiagonalMoments,
    right: DiagonalMoments,
    *,
    variance_floor: float = 1e-4,
) -> float:
    """Return symmetric diagonal-Gaussian KL averaged over feature dimensions."""

    left_var = left.variance(variance_floor)
    right_var = right.variance(variance_floor)
    delta2 = (left.mean - right.mean).square()
    # 0.5 * (KL(P||Q) + KL(Q||P)), divided by dimensionality.
    value = 0.25 * torch.mean(
        left_var / right_var
        + right_var / left_var
        + delta2 * (left_var.reciprocal() + right_var.reciprocal())
        - 2.0
    )
    return float(torch.nan_to_num(value, nan=math.inf, posinf=math.inf).item())


class ClassConditionalChangeDetector:
    """Causal class-conditional two-window Gaussian change detector."""

    def __init__(
        self,
        feature_dim: int,
        *,
        window_size: int = 512,
        ewma_beta: float = 0.9,
        false_alarm_rate: float = 0.05,
        persistence: int = 3,
        warmup_samples: Optional[int] = None,
        cooldown_samples: Optional[int] = None,
        min_class_count: int = 16,
        min_valid_classes: int = 2,
        variance_floor: float = 1e-4,
        min_calibration_scores: int = 20,
    ):
        self.feature_dim = int(feature_dim)
        self.window_size = int(window_size)
        self.ewma_beta = float(ewma_beta)
        self.false_alarm_rate = float(false_alarm_rate)
        self.persistence_required = int(persistence)
        self.warmup_samples = int(self.window_size if warmup_samples is None else warmup_samples)
        self.cooldown_samples = int(
            2 * self.window_size if cooldown_samples is None else cooldown_samples
        )
        self.min_class_count = int(min_class_count)
        self.min_valid_classes = int(min_valid_classes)
        self.variance_floor = float(variance_floor)
        self.threshold = None
        self.min_calibration_scores = int(min_calibration_scores)
        self._validate_configuration()

        self._reference: dict[int, DiagonalMoments] = {}
        self._reset_monitoring(cooldown=0)

    def _validate_configuration(self):
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if self.window_size <= 0:
            raise ValueError("window_size must be positive")
        if not 0.0 <= self.ewma_beta < 1.0:
            raise ValueError("ewma_beta must be in [0, 1)")
        if not 0.0 < self.false_alarm_rate < 1.0:
            raise ValueError("false_alarm_rate must be in (0, 1)")
        if self.persistence_required <= 0:
            raise ValueError("persistence must be positive")
        if self.warmup_samples < 0 or self.cooldown_samples < 0:
            raise ValueError("warmup_samples and cooldown_samples must be non-negative")
        if self.min_class_count <= 0:
            raise ValueError("min_class_count must be positive")
        if not 1 <= self.min_valid_classes <= 2:
            raise ValueError("min_valid_classes must be 1 or 2")
        if self.variance_floor <= 0:
            raise ValueError("variance_floor must be positive")
        if self.min_calibration_scores <= 0:
            raise ValueError("min_calibration_scores must be positive")

    def _prepare_features(self, features) -> torch.Tensor:
        features = _cpu_float_matrix(
            features,
            columns=self.feature_dim,
            name="features",
        )
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-6)

    def _group_moments(self, features, labels) -> dict[int, DiagonalMoments]:
        features = self._prepare_features(features)
        labels = _cpu_binary_labels(labels, rows=features.size(0))
        result = {}
        for label in (0, 1):
            selected = features[labels == label]
            if selected.size(0):
                result[label] = DiagonalMoments.from_features(selected)
        return result

    def _score_moments(
        self,
        left: dict[int, DiagonalMoments],
        right: dict[int, DiagonalMoments],
    ) -> Optional[float]:
        valid = tuple(
            label
            for label in sorted(set(left).intersection(right))
            if left[label].count >= self.min_class_count
            and right[label].count >= self.min_class_count
        )
        if len(valid) < self.min_valid_classes:
            return None
        scores = [
            symmetric_diagonal_gaussian_kl(
                left[label],
                right[label],
                variance_floor=self.variance_floor,
            )
            for label in valid
        ]
        return float(sum(scores) / len(scores))

    def calibrate(self, features, labels) -> float:
        """Set the stable base reference and calibrate tau from adjacent windows."""

        features = self._prepare_features(features)
        labels = _cpu_binary_labels(labels, rows=features.size(0))
        reference = self._group_moments(features, labels)

        blocks = []
        for start in range(0, int(features.size(0)) - self.window_size + 1, self.window_size):
            stop = start + self.window_size
            blocks.append(self._group_moments(features[start:stop], labels[start:stop]))
        null_scores = []
        for left, right in zip(blocks[:-1], blocks[1:]):
            score = self._score_moments(left, right)
            if score is not None and math.isfinite(score):
                null_scores.append(float(score))
        if len(null_scores) < self.min_calibration_scores:
            raise ValueError(
                "insufficient valid base-window discrepancies for calibration: "
                f"need {self.min_calibration_scores}, got {len(null_scores)}"
            )
        quantile = 1.0 - self.false_alarm_rate
        values = torch.tensor(null_scores, dtype=torch.float64)
        threshold = torch.quantile(values, quantile, interpolation="higher")
        self.threshold = float(threshold.item())
        self._reference = reference
        self._reset_monitoring(cooldown=0)
        return self.threshold

    def _reset_monitoring(self, cooldown):
        self._recent_features = torch.empty((0, self.feature_dim), dtype=torch.float32)
        self._recent_labels = torch.empty((0,), dtype=torch.long)
        self._ewma_score = 0.0
        self._persistence_count = 0
        self._samples_since_reference = 0
        self._cooldown_remaining = int(cooldown)

    def _append_recent(self, features, labels):
        self._recent_features = torch.cat([self._recent_features, features], dim=0)
        self._recent_labels = torch.cat([self._recent_labels, labels], dim=0)
        if self._recent_labels.numel() > self.window_size:
            self._recent_features = self._recent_features[-self.window_size :]
            self._recent_labels = self._recent_labels[-self.window_size :]

    def observe(self, features, labels) -> bool:
        """Advance the detector and start a new reference window when a shift is confirmed."""

        if not self._reference:
            raise RuntimeError("calibrate the detector before observing the online stream")
        features = self._prepare_features(features)
        labels = _cpu_binary_labels(labels, rows=features.size(0))
        if features.size(0) == 0:
            return False
        self._append_recent(features, labels)
        batch_size = int(features.size(0))
        self._samples_since_reference += batch_size
        self._cooldown_remaining = max(0, self._cooldown_remaining - batch_size)

        recent = self._group_moments(self._recent_features, self._recent_labels)
        score = self._score_moments(self._reference, recent)
        if score is None:
            self._persistence_count = 0
            return False

        self._ewma_score = self.ewma_beta * self._ewma_score + (1.0 - self.ewma_beta) * float(score)
        eligible = (
            self._samples_since_reference >= self.warmup_samples and self._cooldown_remaining == 0
        )
        if eligible and self._ewma_score > float(self.threshold):
            self._persistence_count += 1
        else:
            self._persistence_count = 0
        if self._persistence_count < self.persistence_required:
            return False

        features = self._prepare_features(self._recent_features)
        self._reference = self._group_moments(features, self._recent_labels)
        self._reset_monitoring(cooldown=self.cooldown_samples)
        return True


@dataclass
class ReplayBatch:
    features: torch.Tensor
    base_logits: torch.Tensor
    labels: torch.Tensor


class PersistentFeatureReplay:
    """FIFO ring buffer of compressed features, frozen base logits and labels."""

    def __init__(self, capacity, feature_dim, *, backfill_size=0, logit_dim=2, seed=0):
        self.capacity = int(capacity)
        self.feature_dim = int(feature_dim)
        self.logit_dim = int(logit_dim)
        if self.capacity <= 0 or self.feature_dim <= 0 or self.logit_dim <= 0:
            raise ValueError("Replay capacity and feature/logit dimensions must be positive")
        if backfill_size < 0:
            raise ValueError("backfill_size must be nonnegative")
        self._storage_capacity = max(self.capacity, backfill_size)
        self._features = torch.empty(
            (self._storage_capacity, self.feature_dim), dtype=torch.float32
        )
        self._base_logits = torch.empty(
            (self._storage_capacity, self.logit_dim), dtype=torch.float32
        )
        self._labels = torch.empty(self._storage_capacity, dtype=torch.long)
        self._size = self._write_pos = self._replay_write_pos = 0
        self._generator = torch.Generator(device="cpu").manual_seed(int(seed))

    def __len__(self):
        return min(self._size, self.capacity)

    def add(self, features, base_logits, labels):
        features = _cpu_float_matrix(features, columns=self.feature_dim, name="features")
        base_logits = _cpu_float_matrix(base_logits, columns=self.logit_dim, name="base_logits")
        labels = _cpu_binary_labels(labels, rows=features.size(0))
        count = labels.numel()
        if base_logits.size(0) != count:
            raise ValueError("features and base_logits row counts must match")
        self._replay_write_pos = (
            0 if count >= self.capacity else (self._replay_write_pos + count) % self.capacity
        )
        capacity = self._storage_capacity
        if count >= capacity:
            features = features[-capacity:]
            base_logits = base_logits[-capacity:]
            labels = labels[-capacity:]
            indices = torch.arange(capacity)
            self._write_pos = 0
        else:
            indices = (torch.arange(count) + self._write_pos) % capacity
            self._write_pos = (self._write_pos + count) % capacity
        self._features[indices] = features
        self._base_logits[indices] = base_logits
        self._labels[indices] = labels
        self._size = min(capacity, self._size + count)

    def _recent_indices(self, count):
        return torch.arange(self._write_pos - count, self._write_pos) % self._storage_capacity

    def recent(self, count):
        """Return the most recent records in arrival order for a new expert."""
        count = min(count, self._size)
        if count <= 0:
            return None
        selected = self._recent_indices(count)
        return ReplayBatch(
            self._features[selected], self._base_logits[selected], self._labels[selected]
        )

    def _draw(self, indices: torch.Tensor, count: int) -> torch.Tensor:
        count = int(count)
        if count <= 0 or indices.numel() == 0:
            return torch.empty((0,), dtype=torch.long)
        if indices.numel() >= count:
            order = torch.randperm(indices.numel(), generator=self._generator)[:count]
            return indices[order]
        draws = torch.randint(
            0,
            indices.numel(),
            (count,),
            generator=self._generator,
        )
        return indices[draws]

    def sample(self, n, device="cpu"):
        if n <= 0 or not self._size:
            return None
        if self.capacity == self._storage_capacity:
            available = torch.arange(len(self))
        else:
            # Backfill can span more records than replay. Visit the replay rows in
            # FIFO slot order so sampling with the same seed gives the same batches.
            available = self._recent_indices(len(self)).roll(self._replay_write_pos)
        labels = self._labels[available]
        zero_ids = available[labels == 0]
        one_ids = available[labels == 1]
        if zero_ids.numel() and one_ids.numel():
            selected = torch.cat([self._draw(zero_ids, n // 2), self._draw(one_ids, n - n // 2)])
            selected = selected[torch.randperm(n, generator=self._generator)]
        else:
            selected = self._draw(available, min(n, len(self)))
        return ReplayBatch(
            self._features[selected].to(device, non_blocking=True),
            self._base_logits[selected].to(device, non_blocking=True),
            self._labels[selected].to(device, non_blocking=True),
        )
