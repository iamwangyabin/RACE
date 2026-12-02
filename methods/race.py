from collections import deque
from itertools import chain
import logging

import torch
from torch.utils.data import DataLoader

from datasets import safe_collate_drop_bad
from utils.protocol_metrics import compute_binary_detection_metrics
from ._trainer import _Trainer
from .race_components import ClassConditionalChangeDetector, PersistentFeatureReplay, ReplayBatch


logger = logging.getLogger()


class RACE(_Trainer):
    """Residual Adaptive Continual Experts for boundary-free online detection."""

    _BASE_STATS_SELECTOR_VERSION = 1
    _BASE_STATS_SELECTOR_STATE_KEY = "race_base_stats_selector"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._calibration_windows = {}
        self._expert_thresholds = {}
        self._fallback_threshold = 0.0
        self._replay = None

    def online_step(self, images, labels):
        targets = self._training_targets(labels)
        images = images.to(self.device, non_blocking=True)
        self.model.backbone.eval()
        if self._replay is None:
            return self._train_base_batch(images, targets)
        return self._train_stream_batch(images, labels, targets)

    def _train_base_batch(self, images, targets):
        head = self.model.base_head
        head.train()
        with torch.no_grad():
            features = self.model.extract_z(self.train_transform(images))
        for _ in range(self.race_inner_steps):
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                loss = self.criterion(head(features), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("RACE produced a non-finite base loss")
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        with torch.no_grad():
            logits = head(features)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("RACE produced non-finite base logits")
            accuracy = (logits.argmax(dim=1) == targets).sum().item() / targets.size(0)
        self.scheduler.step()
        return loss.item(), accuracy

    def _train_stream_batch(self, images, labels, targets):
        """Detect changes and update the active expert on a boundary-free batch."""
        model = self.model
        with torch.no_grad():
            deterministic_x = self.test_transform_tensor(images)
            route_z, route_online_z = model.extract_base_and_online_z(deterministic_x)
            route_z = route_z.detach()
            route_online_z = route_online_z.detach()
            route_base_logits = model.base_head(route_z).detach()
            z, online_z = model.extract_base_and_online_z(self.train_transform(images))

        backfill = self._allocate_for_batch(route_online_z, labels)
        with torch.no_grad():
            pre_update_logits = model.combined_logits_from_z(
                z,
                online_z=online_z,
                expert_id=model.active_stage,
            )

        loss_value, accuracy_value, post_update_logits = self._update_active_expert(
            z, online_z, targets, pre_update_logits, backfill
        )
        self._replay.add(
            route_online_z,
            route_base_logits,
            targets.detach().cpu(),
        )
        if model.active_stage > 0:
            with torch.no_grad():
                score_drift = self._score_drift_from_logits(pre_update_logits, post_update_logits)
                route_logits = model.combined_logits_from_z(
                    route_z, online_z=route_online_z, expert_id=model.active_stage
                )
            self._update_threshold_buffer(
                model.active_stage,
                route_logits,
                targets.detach(),
                score_drift=score_drift,
            )
            model.update_route_stats(model.active_stage, route_online_z)
        return loss_value, accuracy_value

    def after_base_stage_train(self, base_stage_id):
        self._ensure_online_feature_indices()
        # Fit routing and calibration in the feature coordinates selected by the trained head.
        self._rebuild_base_statistics(base_stage_id)

    def online_before_stream(self):
        self._ensure_online_feature_indices()
        model = self.model
        model.base_head.requires_grad_(False)
        self._replay = PersistentFeatureReplay(
            self.race_replay_window,
            model.online_feature_dim,
            backfill_size=self.race_change_backfill_size,
            logit_dim=model.num_classes,
            seed=self.rnd_seed,
        )
        self._detector = ClassConditionalChangeDetector(
            model.online_feature_dim,
            window_size=self.race_change_window,
            ewma_beta=self.race_change_ewma_beta,
            false_alarm_rate=self.race_change_false_alarm_rate,
            persistence=self.race_change_persistence,
            warmup_samples=self.race_change_warmup_samples,
            cooldown_samples=self.race_change_cooldown_samples,
            min_class_count=self.race_change_min_class_count,
            min_valid_classes=self.race_change_min_valid_classes,
            variance_floor=self.race_route_variance_floor,
            min_calibration_scores=self.race_change_calibration_min_scores,
        )
        base_features, base_labels = self._base_change_calibration_data()
        threshold = self._detector.calibrate(base_features, base_labels)
        logger.info(
            "RACE stream ready | base samples=%s | change threshold=%s | replay capacity=%s",
            base_labels.numel(),
            threshold,
            self.race_replay_window,
        )

    def _allocate_for_batch(self, features, labels):
        binary_labels = (labels.detach() != 0).to(device="cpu", dtype=torch.long)
        if not self._detector.observe(features, binary_labels):
            return None
        model = self.model
        if len(model.residual_heads) >= self.race_max_residual_experts:
            raise RuntimeError("RACE reached max_residual_experts")
        head = model.add_residual_head()
        self.optimizer = torch.optim.AdamW(
            [*head.parameters(), model.current_alpha()],
            lr=self.lr,
            weight_decay=self.race_weight_decay,
        )
        self._active_drift_ema = None
        logger.info(
            "RACE allocated residual expert %s at online sample %s",
            model.active_stage,
            self.online_samples_seen + len(labels),
        )
        # The buffer still ends at the preceding batch. Use its recent records
        # for the new expert's routing signature and its first update.
        recent = self._replay.recent(self.race_change_backfill_size)
        if recent is None:
            return None
        model.update_route_stats(model.active_stage, recent.features)
        n = self.race_replay_batch_size
        if n <= 0:
            return None
        return ReplayBatch(
            recent.features[-n:].to(self.device, non_blocking=True),
            recent.base_logits[-n:].to(self.device, non_blocking=True),
            recent.labels[-n:].to(self.device, non_blocking=True),
        )

    def _update_active_expert(self, z, online_z, targets, initial_logits, backfill):
        model = self.model
        if model.active_stage == 0:
            logits = initial_logits
            loss = self.criterion(logits, targets)
        else:
            model.current_head().train()
            model.base_head.eval()
            for _ in range(self.race_inner_steps):
                self.optimizer.zero_grad(set_to_none=True)
                logits = model.combined_logits_from_z(
                    z, online_z=online_z, expert_id=model.active_stage
                )
                loss = self.criterion(logits, targets)
                replay = backfill
                if replay is None:
                    replay = self._replay.sample(self.race_replay_batch_size, device=self.device)
                if replay is not None:
                    replay_logits = self._replay_logits(replay.features, replay.base_logits)
                    loss = loss + self.criterion(replay_logits, replay.labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"RACE produced a non-finite online loss for expert {model.active_stage}"
                    )
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                with torch.no_grad():
                    logits = model.combined_logits_from_z(
                        z, online_z=online_z, expert_id=model.active_stage
                    )
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError("RACE produced non-finite online logits")

        predictions = logits.argmax(dim=1)
        accuracy = (predictions == targets).sum().item() / targets.size(0)
        return loss.item(), accuracy, logits.detach()

    @torch.no_grad()
    def _base_change_calibration_data(self):
        base_stage_id = self._base_stage_id()
        indices = list(self.train_dataset.stage_indices.get(int(base_stage_id), []))
        maximum = self.race_change_calibration_max_samples
        if maximum > 0 and len(indices) > maximum:
            stride = max(1, len(indices) // maximum)
            indices = indices[::stride][:maximum]
        if not indices:
            raise ValueError("RACE change detector found no base-stage samples")

        subset = self.train_dataset.make_eval_subset(indices)
        loader = DataLoader(
            subset,
            batch_size=max(1, min(32, int(self.batchsize) * 2)),
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            collate_fn=safe_collate_drop_bad,
        )
        features = []
        labels = []
        model = self.model
        was_training = self.model.training
        model.eval()
        try:
            for batch in loader:
                if batch is None:
                    continue
                images, _targets, binary_targets = batch
                images = self.test_transform_tensor(images.to(self.device, non_blocking=True))
                _z, online_z = model.extract_base_and_online_z(images)
                features.append(online_z.detach().float().cpu())
                labels.append(torch.as_tensor(binary_targets, dtype=torch.long).cpu())
        finally:
            if was_training:
                self.model.train()
        if not features:
            raise ValueError("RACE could not read any base-stage calibration samples")
        features = torch.cat(features, dim=0)
        labels = torch.cat(labels, dim=0)
        return self._interleave_base_calibration(features, labels)

    def _interleave_base_calibration(self, features, labels):
        """Build deterministic mixed-class windows for null calibration."""
        generator = torch.Generator().manual_seed(int(getattr(self, "rnd_seed", 1) or 0) + 7_919)
        grouped = []
        for label in (0, 1):
            indices = torch.nonzero(labels == label, as_tuple=False).reshape(-1)
            if indices.numel():
                order = torch.randperm(indices.numel(), generator=generator)
                indices = indices[order]
            grouped.append(indices)
        if any(indices.numel() == 0 for indices in grouped):
            raise ValueError("RACE base calibration requires both binary classes")

        mixed = []
        limit = max(int(indices.numel()) for indices in grouped)
        for offset in range(limit):
            for indices in grouped:
                if offset < indices.numel():
                    mixed.append(indices[offset])
        mixed_indices = torch.stack(mixed).long()
        return features[mixed_indices], labels[mixed_indices]

    def _replay_logits(self, features, base_logits):
        model = self.model
        alpha = model.current_alpha().to(dtype=base_logits.dtype)
        return base_logits + alpha * model.current_head()(features)

    def _training_targets(self, labels):
        self.add_new_class(labels)
        indices = [self.exposed_classes.index(label) for label in labels.tolist()]
        return torch.tensor(indices, dtype=labels.dtype, device=self.device)

    def _ensure_online_feature_indices(self):
        model = self.model
        expected_dim = model.online_feature_dim
        if model.online_feature_indices.numel() == expected_dim:
            return

        weights = model.base_head.down.weight.detach().float()
        scores = torch.nan_to_num(weights.pow(2).sum(dim=0).cpu(), nan=0.0, posinf=0.0, neginf=0.0)
        selected = self._select_headweight_indices(scores, expected_dim)
        model.set_online_feature_indices(selected)
        logger.info(
            "RACE online feature selection finalized | raw_dim=%s | selected_dim=%s | "
            "score_mean=%.6f | selected_score_mean=%.6f",
            int(scores.numel()),
            int(selected.numel()),
            float(scores.mean().item()),
            float(scores[selected].mean().item()),
        )

    def _select_headweight_indices(self, scores, selected_dim: int):
        selected_dim = int(selected_dim)
        feature_dim = int(scores.numel())
        if selected_dim <= 0 or selected_dim > feature_dim:
            raise ValueError(f"RACE selected_dim must be in 1..{feature_dim}, got {selected_dim}")

        block_dim = self.race_feature_block_dim
        if (
            block_dim > 0
            and feature_dim % block_dim == 0
            and selected_dim % (feature_dim // block_dim) == 0
        ):
            block_count = feature_dim // block_dim
            per_block = selected_dim // block_count
            selected = []
            for block_id in range(block_count):
                start = block_id * block_dim
                block_scores = scores[start : start + block_dim]
                selected.append(torch.topk(block_scores, k=per_block).indices + start)
            indices = torch.cat(selected, dim=0)
        else:
            indices = torch.topk(scores, k=selected_dim).indices
        return torch.sort(indices.long()).values

    def _decision_scores_from_logits(self, logits):
        logits = logits.float()
        if len(self.exposed_classes) == 2 and self.exposed_classes[0] != 0:
            return logits[:, 0] - logits[:, 1]
        return logits[:, 1] - logits[:, 0]

    def _score_drift_from_logits(self, before_logits, after_logits):
        before_scores = self._decision_scores_from_logits(before_logits).detach().float()
        after_scores = self._decision_scores_from_logits(after_logits).detach().float()
        if before_scores.numel() == 0:
            return 0.0
        scale = torch.std(after_scores, unbiased=False).clamp_min(1e-6)
        return float(torch.mean(torch.abs(after_scores - before_scores)) / scale)

    def _update_threshold_buffer(self, expert_id, logits, labels, score_drift=None):
        if score_drift is not None and not self._calibration_is_stable(score_drift):
            return

        scores = self._decision_scores_from_logits(logits).detach().cpu().tolist()
        binary_labels = [int(self.exposed_classes[i] != 0) for i in labels.detach().cpu().tolist()]
        limit = self.race_calibration_score_window
        window = self._calibration_windows.setdefault(
            expert_id, deque(maxlen=limit if limit > 0 else None)
        )
        window.extend(zip(scores, binary_labels))
        self._expert_thresholds[expert_id] = self._gaussian_midpoint_threshold(window)
        self._refresh_fallback_threshold()

    def _refresh_fallback_threshold(self):
        samples = chain.from_iterable(self._calibration_windows.values())
        self._fallback_threshold = self._gaussian_midpoint_threshold(samples)

    def _calibration_is_stable(self, score_drift):
        beta = min(max(self.race_calibration_drift_ema_beta, 0.0), 0.999)
        previous = self._active_drift_ema
        self._active_drift_ema = (
            score_drift if previous is None else beta * previous + (1.0 - beta) * score_drift
        )
        return self._active_drift_ema <= self.race_calibration_score_drift_threshold

    @staticmethod
    def _gaussian_midpoint_threshold(samples):
        real_scores, fake_scores = [], []
        for score, label in samples:
            if label == 0:
                real_scores.append(score)
            else:
                fake_scores.append(score)
        if not real_scores or not fake_scores:
            return 0.0
        return 0.5 * (sum(real_scores) / len(real_scores) + sum(fake_scores) / len(fake_scores))

    def _threshold_for_expert(self, expert_id):
        fallback = self._fallback_threshold if expert_id > 0 else 0.0
        return self._expert_thresholds.get(expert_id, fallback)

    # Base checkpoints and selector-dependent statistics.

    def _torch_load_checkpoint(self, path):
        checkpoint = super()._torch_load_checkpoint(path)
        metadata = checkpoint.get("metadata", {})
        state = checkpoint.get("method_state", {})
        saved_method = metadata.get("method")
        # Archived RACE checkpoints namespace the feature selector with the saved method name.
        if isinstance(saved_method, str) and saved_method != self.method:
            indices_key = f"{saved_method}_online_feature_indices"
            if "route_stats_by_expert" in state and torch.is_tensor(state.get(indices_key)):
                state["race_online_feature_indices"] = state.pop(indices_key)
                selector_key = f"{saved_method}_base_stats_selector"
                if selector_key in state:
                    state[self._BASE_STATS_SELECTOR_STATE_KEY] = state.pop(selector_key)
                metadata["method"] = self.method
        return checkpoint

    def _checkpoint_method_state(self):
        state = {
            "decision_thresholds": {
                int(expert_id): float(threshold)
                for expert_id, threshold in self._expert_thresholds.items()
            },
            "route_stats_by_expert": {
                int(expert_id): {
                    "count": int(stats["count"]),
                    "mean": stats["mean"].detach().cpu(),
                    "m2": stats["m2"].detach().cpu(),
                }
                for expert_id, stats in self.model.route_stats.items()
            },
        }
        indices = getattr(self.model, "online_feature_indices", None)
        if torch.is_tensor(indices) and indices.numel() > 0:
            state["race_online_feature_indices"] = indices.detach().cpu()
        marker = getattr(self, "_race_base_stats_selector", None)
        if marker is not None:
            state[self._BASE_STATS_SELECTOR_STATE_KEY] = {
                "version": int(marker["version"]),
                "base_stage_id": int(marker["base_stage_id"]),
                "online_feature_indices": marker["online_feature_indices"].detach().cpu(),
            }
        return state

    def _load_checkpoint_method_state(self, state):
        self._expert_thresholds = {
            int(expert_id): float(threshold)
            for expert_id, threshold in state.get("decision_thresholds", {}).items()
        }
        if self._expert_thresholds:
            self._fallback_threshold = self._expert_thresholds.get(
                self.model.active_stage,
                next(iter(self._expert_thresholds.values())),
            )
        self.model.route_stats = {}
        for expert_id, stats in state.get("route_stats_by_expert", {}).items():
            mean = stats.get("mean")
            m2 = stats.get("m2")
            if (
                not torch.is_tensor(mean)
                or not torch.is_tensor(m2)
                or mean.shape != (self.model.online_feature_dim,)
                or m2.shape != mean.shape
            ):
                continue
            self.model.route_stats[int(expert_id)] = {
                "count": int(stats.get("count", 0)),
                "mean": mean.detach().cpu().float(),
                "m2": m2.detach().cpu().float(),
            }

        self._race_base_stats_selector = self._normalize_base_stats_selector(
            state.get(self._BASE_STATS_SELECTOR_STATE_KEY)
        )
        selected_indices = state.get("race_online_feature_indices")
        if torch.is_tensor(selected_indices) and self.race_feature_block_dim == 768:
            try:
                self.model.set_online_feature_indices(selected_indices.cpu())
                logger.info(
                    "Loaded RACE online feature indices from checkpoint | dim=%s",
                    int(selected_indices.numel()),
                )
            except ValueError as exc:
                logger.warning("Ignored incompatible RACE feature indices: %s", exc)

    def _after_base_checkpoint_loaded(self):
        self._ensure_online_feature_indices()
        base_stage_id = self._base_stage_id()

        stats_complete = (
            base_stage_id in self.model.route_stats and base_stage_id in self._expert_thresholds
        )
        selector_matches = self._base_stats_selector_matches_current(base_stage_id)
        if selector_matches and stats_complete:
            return

        reason = (
            "checkpoint statistics incomplete"
            if selector_matches
            else "selector marker missing or mismatched"
        )
        logger.info(
            "Rebuilding RACE base statistics in finalized selector space | stage=%s | reason=%s",
            base_stage_id,
            reason,
        )
        self._rebuild_base_statistics(base_stage_id)

    def _rebuild_base_statistics(self, base_stage_id):
        self._clear_stage_route_and_threshold_statistics(base_stage_id)
        self._rebuild_stage_statistics_from_train_data(base_stage_id)
        self._record_base_stats_selector(base_stage_id)

    @torch.no_grad()
    def _rebuild_stage_statistics_from_train_data(self, stage_id):
        indices = list(self.train_dataset.stage_indices.get(int(stage_id), []))
        if not indices:
            return
        max_samples = self.race_route_rebuild_max_samples
        if max_samples > 0 and len(indices) > max_samples:
            stride = max(1, len(indices) // max_samples)
            indices = indices[::stride][:max_samples]

        model = self.model
        was_training = self.model.training
        model.eval()
        subset = self.train_dataset.make_eval_subset(indices)
        loader = DataLoader(
            subset,
            batch_size=max(1, min(64, self.batchsize * 4)),
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            collate_fn=safe_collate_drop_bad,
        )
        try:
            for batch in loader:
                if batch is None:
                    continue
                images, _targets, binary_targets = batch
                images = self.test_transform_tensor(images.to(self.device, non_blocking=True))
                z, online_z = model.extract_base_and_online_z(images)
                logits = model.combined_logits_from_z(
                    z,
                    online_z=online_z,
                    expert_id=int(stage_id),
                ).detach()
                labels = torch.as_tensor(binary_targets, dtype=torch.long, device=self.device)
                self.model.update_route_stats(stage_id, online_z.detach())
                self._update_threshold_buffer(stage_id, logits, labels, score_drift=None)
        finally:
            if was_training:
                self.model.train()

        stats = self.model.route_stats.get(int(stage_id))
        if stats:
            logger.info(
                "Rebuilt RACE route stats for stage %s from %s samples",
                stage_id,
                stats["count"],
            )

    def _clear_stage_route_and_threshold_statistics(self, stage_id):
        stage_id = int(stage_id)
        self.model.route_stats.pop(stage_id, None)
        self._calibration_windows.pop(stage_id, None)
        self._expert_thresholds.pop(stage_id, None)

        if self._calibration_windows:
            self._refresh_fallback_threshold()
        else:
            self._fallback_threshold = next(iter(self._expert_thresholds.values()), 0.0)

        marker = getattr(self, "_race_base_stats_selector", None)
        if marker is not None and int(marker["base_stage_id"]) == stage_id:
            self._race_base_stats_selector = None

    def _normalize_base_stats_selector(self, marker):
        if not isinstance(marker, dict):
            return None
        indices = marker.get("online_feature_indices")
        if not torch.is_tensor(indices):
            return None
        try:
            version = int(marker.get("version"))
            base_stage_id = int(marker.get("base_stage_id"))
        except (TypeError, ValueError):
            return None
        if version != self._BASE_STATS_SELECTOR_VERSION:
            return None
        return {
            "version": version,
            "base_stage_id": base_stage_id,
            "online_feature_indices": indices.detach().cpu().long().clone(),
        }

    def _base_stats_selector_matches_current(self, base_stage_id):
        marker = getattr(self, "_race_base_stats_selector", None)
        if marker is None or int(marker["base_stage_id"]) != int(base_stage_id):
            return False
        current = getattr(self.model, "online_feature_indices", None)
        if not torch.is_tensor(current):
            return False
        return torch.equal(
            marker["online_feature_indices"],
            current.detach().cpu().long(),
        )

    def _record_base_stats_selector(self, base_stage_id):
        base_stage_id = int(base_stage_id)
        indices = getattr(self.model, "online_feature_indices", None)
        stats_complete = (
            base_stage_id in self.model.route_stats and base_stage_id in self._expert_thresholds
        )
        if not stats_complete or not torch.is_tensor(indices) or indices.numel() == 0:
            self._race_base_stats_selector = None
            return
        self._race_base_stats_selector = {
            "version": self._BASE_STATS_SELECTOR_VERSION,
            "base_stage_id": base_stage_id,
            "online_feature_indices": indices.detach().cpu().long().clone(),
        }

    # Protocol evaluation and diagnostics.

    def _evaluate_protocol_slice(self, indices):
        return self._evaluate_protocol_slice_on_dataset(self.test_dataset, indices)

    @torch.no_grad()
    def _evaluate_protocol_slice_on_dataset(
        self, dataset, indices, *, normalize_loaded_tensors=False
    ):
        loader = DataLoader(
            dataset.make_eval_subset(indices),
            batch_size=self.batchsize * 2,
            shuffle=False,
            num_workers=self.n_worker,
            collate_fn=safe_collate_drop_bad,
        )
        labels, predictions, ranking_scores = [], [], []
        for batch in loader:
            if batch is None:
                continue
            images, _, targets = batch
            if normalize_loaded_tensors:
                images = self.test_transform_tensor(images)
            logits, experts = self.model.routed_logits(images.to(self.device))
            scores = self._decision_scores_from_logits(logits + self.mask).cpu()
            thresholds = [self._threshold_for_expert(i) for i in experts.tolist()]
            labels.extend(targets.tolist())
            predictions.extend(
                int(score >= cutoff) for score, cutoff in zip(scores.tolist(), thresholds)
            )
            ranking_scores.extend((scores - scores.new_tensor(thresholds)).tolist())
        return compute_binary_detection_metrics(labels, predictions, ranking_scores)

    def _method_summary_payload(self):
        model = self.model
        return {
            "stream_finished": self.phase == "done" and self._replay is not None,
            "residual_expert_count": len(model.residual_heads),
            "residual_expert_parameters": [
                sum(p.numel() for p in head.parameters()) for head in model.residual_heads
            ],
            "selected_feature_dim": model.online_feature_dim,
            "replay": {"size": len(self._replay)} if self._replay is not None else {},
        }
