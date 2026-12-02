from itertools import chain

import torch
from torch.utils.data import Sampler


class ManifestStreamSampler(Sampler):
    """Seeded GenStream order for base training, boundary-free streaming and evaluation."""

    def __init__(
        self, data_source, stage_indices, *, seed, stage_blurry_n, stage_blurry_m, base_stage=None
    ):
        self.targets = data_source.targets
        self.seed = seed
        self.stage_blurry_n = stage_blurry_n
        self.stage_blurry_m = stage_blurry_m
        self.base_stage = base_stage
        self._validate_stage_blurry_args()
        self.stage_order = sorted(stage_indices)
        self._base_stage_indices = self._temporal_blurry_stage_indices(stage_indices)
        self.stage_end_offsets = {}
        offset = 0
        for stage in self.stage_order:
            offset += len(self._base_stage_indices[stage])
            self.stage_end_offsets[stage] = offset
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.stage_indices = {
            stage: self._interleave_stage_indices(stage, indices)
            for stage, indices in self._base_stage_indices.items()
        }

    def __iter__(self):
        if self.base_stage is not None:
            return iter(self.stage_indices[self.base_stage])
        return chain.from_iterable(self.stage_indices[stage] for stage in self.stage_order)

    def __len__(self):
        if self.base_stage is not None:
            return len(self.stage_indices[self.base_stage])
        return sum(len(indices) for indices in self.stage_indices.values())

    def _validate_stage_blurry_args(self) -> None:
        if not 0 <= self.stage_blurry_n <= 100:
            raise ValueError(f"stage_blurry_n must be in [0, 100], got {self.stage_blurry_n}")
        if not 0 <= self.stage_blurry_m <= 100:
            raise ValueError(f"stage_blurry_m must be in [0, 100], got {self.stage_blurry_m}")

    def _temporal_blurry_stage_indices(self, stage_indices) -> dict[int, list[int]]:
        """Leak selected samples only to adjacent protocol time buckets.

        ``stage_blurry_n=100`` or ``stage_blurry_m=0`` recovers the original
        hard-boundary stream exactly. Lower ``n`` makes more samples eligible
        for temporal leakage, and higher ``m`` moves more eligible samples into
        the previous/next stage. Each sample is still exposed once.
        """
        base = {stage_id: list(stage_indices[stage_id]) for stage_id in self.stage_order}
        blurry_order = [stage for stage in self.stage_order if stage != self.base_stage]
        if len(blurry_order) <= 1 or self.stage_blurry_n == 100 or self.stage_blurry_m == 0:
            return base

        kept = {
            stage_id: ([] if stage_id in blurry_order else list(base[stage_id]))
            for stage_id in self.stage_order
        }
        incoming = {stage_id: [] for stage_id in self.stage_order}
        eligible_ratio = 100 - self.stage_blurry_n

        for pos, stage_id in enumerate(blurry_order):
            indices = list(base[stage_id])
            if not indices:
                continue

            generator = torch.Generator().manual_seed(self.seed + 1_000_003 + int(stage_id))
            perm = torch.randperm(len(indices), generator=generator).tolist()
            shuffled = [indices[i] for i in perm]

            eligible_count = len(shuffled) * eligible_ratio // 100
            outgoing_count = eligible_count * self.stage_blurry_m // 100
            outgoing = shuffled[:outgoing_count]
            kept[stage_id].extend(shuffled[outgoing_count:])

            if not outgoing:
                continue

            neighbors = []
            if pos > 0:
                neighbors.append(blurry_order[pos - 1])
            if pos + 1 < len(blurry_order):
                neighbors.append(blurry_order[pos + 1])

            if len(neighbors) == 1:
                incoming[neighbors[0]].extend(outgoing)
            else:
                split = len(outgoing) // 2
                incoming[neighbors[0]].extend(outgoing[:split])
                incoming[neighbors[1]].extend(outgoing[split:])

        return {stage_id: kept[stage_id] + incoming[stage_id] for stage_id in self.stage_order}

    def _interleave_stage_indices(self, stage_id: int, indices: list[int]) -> list[int]:
        if len(indices) <= 1:
            return indices

        grouped = {}
        for index in indices:
            label = int(self.targets[index])
            grouped.setdefault(label, []).append(index)

        generator = torch.Generator().manual_seed(self.seed + stage_id + self.epoch * 1_000_003)
        labels = sorted(grouped)
        label_perm = torch.randperm(len(labels), generator=generator).tolist()
        labels = [labels[i] for i in label_perm]

        for label in labels:
            group = grouped[label]
            perm = torch.randperm(len(group), generator=generator).tolist()
            grouped[label] = [group[i] for i in perm]

        cursors = {label: 0 for label in labels}
        ordered = []
        while len(ordered) < len(indices):
            for label in labels:
                cursor = cursors[label]
                group = grouped[label]
                if cursor >= len(group):
                    continue
                ordered.append(group[cursor])
                cursors[label] = cursor + 1
        return ordered
