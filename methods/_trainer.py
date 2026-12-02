import datetime
import json
import logging
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torchvision import transforms

from datasets import GenStreamDataset, OnlineIterDataset, safe_collate_drop_bad
from models import RACE as RACEModel
from utils.onlinesampler import ManifestStreamSampler
from utils.protocol_metrics import (
    DETECTION_METRICS,
    PROTOCOL_METRICS_SCHEMA_VERSION,
    StageMetrics,
    build_protocol_metric_matrix,
    compute_online_metrics,
    compute_protocol_matrix_summary,
)

logger = logging.getLogger()
mp.set_sharing_strategy('file_system')

DATASET_NAME = "GenStream"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


def _collate_online_stream(batch):
    return safe_collate_drop_bad(batch), len(batch)


_DISTRIBUTED_WORLD_SIZE_ENV = (
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "SLURM_NTASKS",
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
)
_DISTRIBUTED_RANK_ENV = (
    "RANK",
    "LOCAL_RANK",
    "SLURM_PROCID",
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
)


def _distributed_launch_value(names, default):
    values = []
    for name in names:
        raw = os.environ.get(name)
        if raw in (None, ""):
            continue
        try:
            values.append(int(raw))
        except ValueError as exc:
            raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc
    return max(values, default=default)


def _ensure_single_process_launch():
    requested_world_size = _distributed_launch_value(
        _DISTRIBUTED_WORLD_SIZE_ENV,
        1,
    )
    requested_rank = _distributed_launch_value(_DISTRIBUTED_RANK_ENV, 0)
    if dist.is_available() and dist.is_initialized():
        requested_world_size = max(requested_world_size, dist.get_world_size())
    if requested_world_size > 1 or requested_rank > 0:
        raise RuntimeError(
            "GenStream uses a single-process online stream. "
            "Run `python3 main.py ...` with one visible GPU."
        )


class _Trainer:
    def __init__(self, **kwargs) -> None:
        self.__dict__.update(kwargs)

        self.start_time = time.time()
        self.eval_interval = int(getattr(self, "eval_interval", 20000) or 0)
        self.base_stage_epochs = int(getattr(self, "base_stage_epochs", 1) or 0)
        if self.base_stage_epochs <= 0:
            raise ValueError("RACE requires at least one supervised base epoch")
        if self.race_inner_steps <= 0:
            raise ValueError("race_inner_steps must be positive")
        self.save_base_checkpoint = bool(getattr(self, "save_base_checkpoint", False))
        self.load_base_checkpoint = getattr(self, "load_base_checkpoint", None) or None
        self.base_checkpoint_dir = getattr(self, "base_checkpoint_dir", None)

        # These will be fully initialized once dataset size is known.
        self.phase = "init"
        self.online_samples_seen = 0
        self._next_stream_eval_at = self.eval_interval if self.eval_interval > 0 else None
        self._base_checkpoint_loaded = False
        self._loaded_base_samples_seen = 0
        self._loaded_base_stage_metrics_payload = []
        self._file_log_handler = None
        self.train_log_path = None

        # Online exposure semantics are intentionally single-process. Splitting
        # one stream update across ranks changes both ordering and batch meaning.
        _ensure_single_process_launch()

        if self.batchsize <= 0:
            raise ValueError(f"batchsize must be positive, got {self.batchsize}")

        run_name = self.note or self.method or "run"
        self.log_dir = os.path.join(self.log_path, run_name)

        os.makedirs(self.log_dir, exist_ok=True)

    def _resolve_device(self, gpu):
        if torch.cuda.is_available():
            return torch.device(f"cuda:{gpu % torch.cuda.device_count()}")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _init_file_logging(self):
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            if getattr(handler, "_genstream_train_file", False):
                root_logger.removeHandler(handler)
                handler.close()

        self.train_log_path = os.path.join(self.log_dir, f"seed_{self.rnd_seed}_train.log")
        formatter = None
        if root_logger.handlers:
            formatter = root_logger.handlers[0].formatter
        if formatter is None:
            formatter = logging.Formatter(
                "%(asctime)s [%(levelname)s] %(filename)s:%(lineno)d > %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )

        handler = logging.FileHandler(self.train_log_path, mode="w", encoding="utf-8")
        handler.setLevel(logging.INFO)
        handler.setFormatter(formatter)
        handler._genstream_train_file = True
        root_logger.addHandler(handler)
        self._file_log_handler = handler
        logger.info("Writing training log to %s", self.train_log_path)

    def _close_file_logging(self):
        handler = getattr(self, "_file_log_handler", None)
        if handler is None:
            return
        root_logger = logging.getLogger()
        root_logger.removeHandler(handler)
        handler.close()
        self._file_log_handler = None

    def _metric_slug(self, value):
        slug = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(value)).strip("_")
        return slug or "unknown"

    def setup_dataset(self):
        mean = IMAGENET_MEAN
        std = IMAGENET_STD
        inp_size = IMAGE_SIZE
        self.inp_size = inp_size
        self.train_transform = transforms.Compose([
            lambda x: (x * 255).to(torch.uint8),
            transforms.Resize((inp_size, inp_size)),
            transforms.RandomCrop(inp_size, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.AutoAugment(transforms.AutoAugmentPolicy.IMAGENET),
            lambda x: x.float() / 255,
            transforms.Normalize(mean, std),
        ])
        self.test_transform = transforms.Compose([
            transforms.Resize((inp_size, inp_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        self.test_transform_tensor = transforms.Compose([
            transforms.Resize((inp_size, inp_size)),
            transforms.Normalize(mean, std),
        ])
        self.load_transform = transforms.Compose([
            transforms.Resize((inp_size, inp_size)),
            transforms.ToTensor(),
        ])

        data_options = {
            "root": self.data_root,
            "protocol_path": self.protocol_path,
            "index_path": self.index_path,
            "image_column": self.image_column,
            "face_bbox_path": getattr(self, "face_bbox_path", None),
        }
        self.train_dataset = GenStreamDataset(train=True, transform=self.load_transform, **data_options)
        self.n_classes = len(self.train_dataset.label_space)
        self.online_iter_dataset = OnlineIterDataset(self.train_dataset)
        self.test_dataset = GenStreamDataset(train=False, transform=self.test_transform, **data_options)

        self.protocol_stage_ids = list(self.train_dataset.active_stage_ids)
        if not self.protocol_stage_ids:
            raise ValueError("GenStream protocol has no non-empty training stages.")
        self.protocol_stage_count = len(self.protocol_stage_ids)
        self.protocol_generator_order = self.train_dataset.generator_order

        self.train_sampler = ManifestStreamSampler(
            self.online_iter_dataset,
            self.train_dataset.stage_indices,
            seed=self.rnd_seed,
            stage_blurry_n=getattr(self, "stage_blurry_n", 100),
            stage_blurry_m=getattr(self, "stage_blurry_m", 0),
            base_stage=self._base_stage_id(),
        )
        self.protocol_exposure_by_generator = self._build_protocol_exposure_by_generator()
        self.train_dataloader = DataLoader(
            self.online_iter_dataset,
            batch_size=self.batchsize,
            sampler=self.train_sampler,
            pin_memory=False,
            num_workers=self.n_worker,
            persistent_workers=self.n_worker > 0,
            collate_fn=safe_collate_drop_bad,
        )
        self._log_protocol_stream_metadata()

        self.exposed_classes = []
        self.mask = torch.zeros(self.n_classes, device=self.device) - torch.inf

    def _base_stage_id(self):
        return self.protocol_stage_ids[0]

    def _online_stage_ids(self):
        return self.protocol_stage_ids[1:]

    def _build_protocol_exposure_by_generator(self):
        """Map each home generator to its actual first/last stream bucket."""
        sampler_indices = self.train_sampler.stage_indices
        home_stage_ids = getattr(self.train_dataset, "online_stage_targets", [])
        bounds = {
            stage_id: {"first_stage_id": None, "last_stage_id": None}
            for stage_id in range(len(self.protocol_generator_order))
        }

        for exposure_stage_id, indices in sampler_indices.items():
            home_stages = set()
            for index in indices:
                if index < 0 or index >= len(home_stage_ids):
                    raise IndexError(f"Protocol sampler index out of range: {index}")
                home_stages.add(int(home_stage_ids[index]))
            for home_stage_id in home_stages:
                if home_stage_id not in bounds:
                    raise ValueError(
                        f"Protocol sample references unknown home stage {home_stage_id}"
                    )
                item = bounds[home_stage_id]
                first_stage_id = item["first_stage_id"]
                last_stage_id = item["last_stage_id"]
                item["first_stage_id"] = (
                    int(exposure_stage_id)
                    if first_stage_id is None
                    else min(int(first_stage_id), int(exposure_stage_id))
                )
                item["last_stage_id"] = (
                    int(exposure_stage_id)
                    if last_stage_id is None
                    else max(int(last_stage_id), int(exposure_stage_id))
                )

        exposure_by_generator = {}
        for stage_id, entry in enumerate(self.protocol_generator_order):
            item = bounds[stage_id]
            first_stage_id = item["first_stage_id"]
            last_stage_id = item["last_stage_id"]
            if first_stage_id is None or last_stage_id is None:
                first_stage_id = stage_id
                last_stage_id = stage_id
            exposure_by_generator[entry["generator_name"]] = {
                "first_stage_id": int(first_stage_id),
                "last_stage_id": int(last_stage_id),
            }
        return exposure_by_generator

    def _seen_protocol_generators(self, stage_id):
        return [
            generator_name
            for generator_name in self._protocol_generator_names()
            if self.protocol_exposure_by_generator.get(generator_name, {}).get(
                "first_stage_id",
                stage_id + 1,
            ) <= stage_id
        ]

    def _seen_protocol_generators_at_online_sample(self, sample_count):
        """Return generators present in the exact consumed stream prefix."""
        sample_count = max(0, int(sample_count))
        home_stage_ids = getattr(self.train_dataset, "online_stage_targets", [])
        seen_home_stages = {
            int(home_stage_ids[index])
            for index in self.train_sampler.stage_indices[self._base_stage_id()]
        }

        remaining = sample_count
        for exposure_stage_id in self._online_stage_ids():
            if remaining <= 0:
                break
            stage_indices = self.train_sampler.stage_indices.get(exposure_stage_id, [])
            consumed = stage_indices[:remaining]
            seen_home_stages.update(int(home_stage_ids[index]) for index in consumed)
            remaining -= len(consumed)

        return [
            generator_name
            for generator_id, generator_name in enumerate(self._protocol_generator_names())
            if generator_id in seen_home_stages
        ]

    def _exposed_train_indices_by_generator(self, stage_id):
        """Group only samples that have actually appeared by this bucket."""
        generator_names = self._protocol_generator_names()
        home_stage_ids = getattr(self.train_dataset, "online_stage_targets", [])
        grouped = {generator_name: [] for generator_name in generator_names}
        for exposure_stage_id, indices in self.train_sampler.stage_indices.items():
            if int(exposure_stage_id) > int(stage_id):
                continue
            for index in indices:
                home_stage_id = int(home_stage_ids[index])
                if 0 <= home_stage_id < len(generator_names):
                    grouped[generator_names[home_stage_id]].append(index)
        return {
            generator_name: indices
            for generator_name, indices in grouped.items()
            if indices
        }

    def _log_protocol_stream_metadata(self):
        stage_indices = getattr(self.train_dataset, "stage_indices", {})
        base_stage_id = self._base_stage_id()
        base_samples = len(stage_indices[base_stage_id]) * self.base_stage_epochs
        online_stage_ids = self._online_stage_ids()
        online_samples = sum(
            len(stage_indices.get(stage_id, []))
            for stage_id in online_stage_ids
        )
        logger.info(
            "Protocol stream | base_stage=%s | base_epochs=%s | online_stages=%s | learner labels: binary | task slots: %s | base samples: %s | online samples: %s | temporal blurry n=%s m=%s",
            base_stage_id,
            self.base_stage_epochs,
            len(online_stage_ids),
            self.protocol_stage_count,
            base_samples,
            online_samples,
            getattr(self, "stage_blurry_n", 100),
            getattr(self, "stage_blurry_m", 0),
        )

    def _skip_empty_batch(self, batch, context):
        if batch is None:
            logger.warning("Skipping empty %s batch after dropping unreadable samples.", context)
            return True
        return False

    def setup_model(self):
        self.model = RACEModel(
            num_classes=self.n_classes,
            pretrained=self.pretrained,
            backbone_name=self.backbone,
            race_rank=self.race_rank,
            race_online_rank=self.race_online_rank,
            race_replay_dim=self.race_replay_dim,
            race_alpha_init=self.race_alpha_init,
            race_route_min_count=self.race_route_min_count,
            race_route_variance_floor=self.race_route_variance_floor,
        ).to(self.device)
        self.criterion = torch.nn.functional.cross_entropy
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        steps = max(1, math.ceil(self.total_training_samples / self.batchsize))
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=steps)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        logger.info("Base optimizer AdamW | lr=%s | cosine schedule steps=%s", self.lr, steps)

        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Total Parameters :\t{n_params}")
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        learnables = [n for n, p in self.model.named_parameters() if p.requires_grad]
        logger.info(f"Learnable Parameters :\t{n_params}")
        logger.info(learnables)
        logger.info("")

    def _protocol_eval_average(self, stage_metric: StageMetrics, metric_name="accuracy"):
        values = [
            metrics.get(metric_name)
            for metrics in stage_metric.internal_metrics_by_generator.values()
            if metrics.get(metric_name) is not None
        ]
        if not values:
            return 0.0 if metric_name in {"accuracy", "f1"} else None
        return sum(values) / len(values)

    def _valid_metric_average(self, values, metric_name="accuracy"):
        valid = [float(value) for value in values if value is not None]
        if not valid:
            return 0.0 if metric_name in {"accuracy", "f1"} else None
        return sum(valid) / len(valid)

    def _protocol_metric_payload(self, stage_metric: StageMetrics):
        return {
            "stage_id": stage_metric.stage_id,
            "new_generators": stage_metric.new_generators,
            "internal_metrics_by_generator": stage_metric.internal_metrics_by_generator,
            "matrix_metrics_by_generator": stage_metric.matrix_metrics_by_generator,
            "external_metrics_by_subset": stage_metric.external_metrics_by_subset,
            "internal_accuracy_by_generator": stage_metric.internal_accuracy_by_generator,
            "external_accuracy_by_subset": stage_metric.external_accuracy_by_subset,
        }

    def _stage_metric_from_payload(self, payload):
        return StageMetrics(
            stage_id=int(payload["stage_id"]),
            internal_metrics_by_generator=dict(
                payload.get("internal_metrics_by_generator", {})
            ),
            external_metrics_by_subset=dict(
                payload.get("external_metrics_by_subset", {})
            ),
            new_generators=list(payload.get("new_generators", [])),
            matrix_metrics_by_generator=dict(
                payload.get("matrix_metrics_by_generator", {})
            ),
        )

    def _base_checkpoint_directory(self):
        configured = getattr(self, "base_checkpoint_dir", None)
        if configured:
            return os.path.abspath(os.path.expanduser(configured))
        return os.path.abspath(
            os.path.join(getattr(self, "log_path", "run_logs"), "base_checkpoints")
        )

    def _default_base_checkpoint_path(self):
        base_stage_id = self._base_stage_id()
        protocol_name = os.path.splitext(os.path.basename(self.protocol_path))[0]
        filename = (
            f"base_{self._metric_slug(self.method)}"
            f"_{self._metric_slug(self.backbone)}"
            f"_{self._metric_slug(protocol_name)}"
            f"_seed{self.rnd_seed}"
            f"_stage{base_stage_id}"
            f"_epochs{self.base_stage_epochs}.pt"
        )
        return os.path.join(self._base_checkpoint_directory(), filename)

    def _resolve_load_base_checkpoint_path(self):
        configured = getattr(self, "load_base_checkpoint", None)
        if not configured:
            return None
        configured = str(configured)
        if configured.lower() == "auto":
            return self._default_base_checkpoint_path()
        return os.path.abspath(os.path.expanduser(configured))

    def _collect_rng_state(self):
        state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["cuda_all"] = torch.cuda.get_rng_state_all()
        return state

    def _restore_rng_state(self, rng_state):
        if not isinstance(rng_state, dict):
            return
        try:
            if "python" in rng_state:
                random.setstate(rng_state["python"])
            if "numpy" in rng_state:
                np.random.set_state(rng_state["numpy"])
            if "torch" in rng_state:
                torch.set_rng_state(rng_state["torch"].cpu())
        except Exception as e:
            logger.warning("Failed to restore CPU RNG state from base checkpoint: %s", e)

        cuda_states = rng_state.get("cuda_all")
        if not torch.cuda.is_available() or not cuda_states:
            return
        try:
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])
            else:
                local_index = int(getattr(self, "gpu", 0) or 0)
                cuda_state = cuda_states[min(local_index, len(cuda_states) - 1)].cpu()
                torch.cuda.set_rng_state(cuda_state, device=self.device)
        except Exception as e:
            logger.warning("Failed to restore CUDA RNG state from base checkpoint: %s", e)

    def _torch_load_checkpoint(self, path):
        return torch.load(path, map_location=self.device, weights_only=False)

    def _protocol_generator_names(self):
        return [
            entry["generator_name"]
            for entry in getattr(self, "protocol_generator_order", [])
        ]

    def _validate_base_checkpoint(self, checkpoint, path):
        metadata = checkpoint.get("metadata", {})
        if metadata.get("format_version") != 1:
            raise ValueError(
                f"Unsupported base checkpoint format in {path}: "
                f"{metadata.get('format_version')!r}"
            )

        checks = [
            ("method", metadata.get("method"), self.method),
            ("backbone", metadata.get("backbone"), self.backbone),
            ("n_classes", metadata.get("n_classes"), self.n_classes),
            ("base_stage_id", metadata.get("base_stage_id"), self._base_stage_id()),
            (
                "base_stage_epochs",
                metadata.get("base_stage_epochs"),
                self.base_stage_epochs,
            ),
        ]
        if self.rnd_seed is not None:
            checks.append(("rnd_seed", metadata.get("rnd_seed"), self.rnd_seed))

        mismatches = []
        for name, saved, expected in checks:
            if saved is None:
                mismatches.append(f"{name}: missing != {expected!r}")
            elif saved != expected:
                mismatches.append(f"{name}: {saved!r} != {expected!r}")

        saved_generators = metadata.get("protocol_generators")
        current_generators = self._protocol_generator_names()
        if saved_generators != current_generators:
            base_stage_id = self._base_stage_id()
            saved_base_generator = (
                saved_generators[base_stage_id]
                if isinstance(saved_generators, list)
                and 0 <= base_stage_id < len(saved_generators)
                else None
            )
            current_base_generator = (
                current_generators[base_stage_id]
                if 0 <= base_stage_id < len(current_generators)
                else None
            )
            if saved_base_generator != current_base_generator:
                mismatches.append("protocol generator order differs")
            else:
                logger.warning(
                    "Reusing base checkpoint across protocol changes: saved_n_tasks=%s current_n_tasks=%s saved_base=%s current_base=%s",
                    metadata.get("n_tasks"),
                    self.protocol_stage_count,
                    saved_base_generator,
                    current_base_generator,
                )

        if mismatches:
            details = "; ".join(mismatches)
            raise ValueError(f"Base checkpoint {path} does not match this run: {details}")

    def _save_base_checkpoint(self, stage_metrics, samples_cnt):
        if not self.save_base_checkpoint:
            return None

        output_path = self._default_base_checkpoint_path()
        method_state = self._checkpoint_method_state()
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        checkpoint = {
            "metadata": {
                "format_version": 1,
                "created_at": datetime.datetime.now().isoformat(),
                "method": self.method,
                "backbone": self.backbone,
                "rnd_seed": self.rnd_seed,
                "protocol_path": self.protocol_path,
                "protocol_generators": self._protocol_generator_names(),
                "base_stage_id": self._base_stage_id(),
                "base_stage_epochs": self.base_stage_epochs,
                "n_classes": self.n_classes,
                "n_tasks": self.protocol_stage_count,
                "global_batchsize": self.batchsize,
                "input_size": self.inp_size,
            },
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "trainer_state": {
                "task_id": self.model.active_stage,
                "exposed_classes": list(self.exposed_classes),
                "mask": self.mask.detach().cpu(),
                "phase": self.phase,
                "samples_cnt": int(samples_cnt),
                "online_samples_seen": int(self.online_samples_seen),
                "next_stream_eval_at": self._next_stream_eval_at,
            },
            "stage_metrics": [
                self._protocol_metric_payload(item)
                for item in stage_metrics
            ],
            "method_state": method_state,
            "rng_state": self._collect_rng_state(),
        }
        torch.save(checkpoint, output_path)
        logger.info("Saved reusable base-stage checkpoint to %s", output_path)

        return output_path

    def _load_base_checkpoint_if_requested(self):
        path = self._resolve_load_base_checkpoint_path()
        if path is None:
            return
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Base checkpoint not found: {path}")

        checkpoint = self._torch_load_checkpoint(path)
        self._validate_base_checkpoint(checkpoint, path)

        self.model.load_state_dict(checkpoint["model_state"])
        trainer_state = checkpoint.get("trainer_state", {})
        self.exposed_classes = [
            int(item)
            for item in trainer_state.get("exposed_classes", self.exposed_classes)
        ]
        mask = trainer_state.get("mask")
        if torch.is_tensor(mask):
            self.mask = mask.to(self.device)
        self.online_samples_seen = int(trainer_state.get("online_samples_seen", 0))
        next_stream_eval_at = trainer_state.get(
            "next_stream_eval_at",
            self._next_stream_eval_at,
        )
        self._next_stream_eval_at = (
            None if next_stream_eval_at is None else int(next_stream_eval_at)
        )
        self._loaded_base_samples_seen = int(trainer_state.get("samples_cnt", 0))
        self._loaded_base_stage_metrics_payload = list(
            checkpoint.get("stage_metrics", [])
        )
        method_state = checkpoint.get("method_state", {})
        if method_state:
            self._load_checkpoint_method_state(method_state)
        self._after_base_checkpoint_loaded()
        self._restore_rng_state(checkpoint.get("rng_state"))
        self._base_checkpoint_loaded = True
        self.phase = "base_loaded"
        logger.info("Loaded supervised base checkpoint %s | samples=%s", path, self._loaded_base_samples_seen)

    def _format_metric_value(self, value):
        return "n/a" if value is None else f"{value:.4f}"

    def _log_protocol_eval_details(self, stage_metric: StageMetrics, *, stream_sample=None):
        if stream_sample is None:
            logger.info(
                "Protocol Eval Detail | stage %s | generator | acc | f1 | ap | auc",
                stage_metric.stage_id,
            )
            row_format = (
                "Protocol Eval Detail | stage %s | %s | acc %s | f1 %s | ap %s | auc %s"
            )
            row_args_prefix = (stage_metric.stage_id,)
        else:
            logger.info(
                "Protocol Stream Eval Detail | online_sample %s | stage %s | generator | acc | f1 | ap | auc",
                stream_sample,
                stage_metric.stage_id,
            )
            row_format = (
                "Protocol Stream Eval Detail | online_sample %s | stage %s | %s | acc %s | f1 %s | ap %s | auc %s"
            )
            row_args_prefix = (stream_sample, stage_metric.stage_id)

        for generator_name, metrics in stage_metric.internal_metrics_by_generator.items():
            logger.info(
                row_format,
                *row_args_prefix,
                generator_name,
                self._format_metric_value(metrics.get("accuracy")),
                self._format_metric_value(metrics.get("f1")),
                self._format_metric_value(metrics.get("ap")),
                self._format_metric_value(metrics.get("auc")),
            )

    def _log_protocol_eval(self, stage_metric: StageMetrics, stage_name: str, *, stream_sample=None):
        internal_avg = {
            metric_name: self._protocol_eval_average(stage_metric, metric_name)
            for metric_name in DETECTION_METRICS
        }
        current_metrics = stage_metric.internal_metrics_by_generator.get(stage_name, {})
        current_by_metric = {
            metric_name: current_metrics.get(metric_name)
            for metric_name in DETECTION_METRICS
        }
        if stream_sample is None:
            logger.info(
                "Protocol Eval | stage %s | avg acc %s | f1 %s | ap %s | auc %s | current acc %s | f1 %s | ap %s | auc %s",
                stage_metric.stage_id,
                self._format_metric_value(internal_avg["accuracy"]),
                self._format_metric_value(internal_avg["f1"]),
                self._format_metric_value(internal_avg["ap"]),
                self._format_metric_value(internal_avg["auc"]),
                self._format_metric_value(current_by_metric["accuracy"]),
                self._format_metric_value(current_by_metric["f1"]),
                self._format_metric_value(current_by_metric["ap"]),
                self._format_metric_value(current_by_metric["auc"]),
            )
        else:
            logger.info(
                "Protocol Stream Eval | online_sample %s | stage %s | avg acc %s | f1 %s | ap %s | auc %s | current acc %s | f1 %s | ap %s | auc %s",
                stream_sample,
                stage_metric.stage_id,
                self._format_metric_value(internal_avg["accuracy"]),
                self._format_metric_value(internal_avg["f1"]),
                self._format_metric_value(internal_avg["ap"]),
                self._format_metric_value(internal_avg["auc"]),
                self._format_metric_value(current_by_metric["accuracy"]),
                self._format_metric_value(current_by_metric["f1"]),
                self._format_metric_value(current_by_metric["ap"]),
                self._format_metric_value(current_by_metric["auc"]),
            )
        self._log_protocol_eval_details(stage_metric, stream_sample=stream_sample)

    def _stage_id_for_seen_samples(self, sample_count: int) -> int:
        stage_ids = self._online_stage_ids()
        if not stage_ids:
            return self.protocol_stage_ids[-1]
        offset = 0
        sampler_indices = self.train_sampler.stage_indices
        for stage_id in stage_ids:
            offset += len(sampler_indices.get(stage_id, []))
            if sample_count <= offset:
                return stage_id
        return stage_ids[-1]

    def _maybe_run_stream_eval(self, stream_metrics):
        if self.eval_interval <= 0 or self._next_stream_eval_at is None:
            return

        if self.online_samples_seen < self._next_stream_eval_at:
            return

        scheduled_sample = int(self._next_stream_eval_at)
        stream_sample = int(self.online_samples_seen)
        while self._next_stream_eval_at <= stream_sample:
            self._next_stream_eval_at += self.eval_interval

        eval_stage_id = self._stage_id_for_seen_samples(stream_sample)
        stage_name = self.protocol_generator_order[eval_stage_id]["generator_name"]
        seen_generators = self._seen_protocol_generators_at_online_sample(
            stream_sample
        )
        stage_metric = self._evaluate_protocol_stage(
            eval_stage_id,
            seen_generators=seen_generators,
        )
        self._log_protocol_eval(stage_metric, stage_name, stream_sample=stream_sample)
        stream_payload = self._protocol_metric_payload(stage_metric)
        stream_payload["online_sample"] = stream_sample
        stream_payload["scheduled_online_sample"] = scheduled_sample
        stream_metrics.append(stream_payload)

    def _maybe_report_training(self, samples_cnt, loss, acc, next_report_at, report_period):
        if samples_cnt >= next_report_at:
            self.report_training(samples_cnt, loss, acc)
            while next_report_at <= samples_cnt:
                next_report_at += report_period
        return next_report_at

    def _evaluate_and_log_stage(self, stage_id, stage_metrics):
        stage_name = self.protocol_generator_order[stage_id]["generator_name"]
        stage_metric = self._evaluate_protocol_stage(
            stage_id,
            include_full_matrix=True,
        )
        stage_metrics.append(stage_metric)
        self._log_protocol_eval(stage_metric, stage_name)
        self._log_protocol_train_eval(stage_id, stage_name)

    def _log_protocol_train_eval(self, stage_id, stage_name):
        train_scores = {}
        max_train_eval_samples = int(
            getattr(self, "protocol_train_eval_max_samples", 5000) or 0
        )
        exposed_indices = self._exposed_train_indices_by_generator(stage_id)
        for generator_name, indices in exposed_indices.items():
            if max_train_eval_samples > 0 and len(indices) > max_train_eval_samples:
                stride = max(1, len(indices) // max_train_eval_samples)
                indices = indices[::stride][:max_train_eval_samples]
            train_scores[generator_name] = self._evaluate_protocol_slice_on_dataset(
                self.train_dataset,
                indices,
                normalize_loaded_tensors=True,
            )
        if not train_scores:
            return
        avg_scores = {
            metric_name: self._valid_metric_average(
                [scores.get(metric_name) for scores in train_scores.values()],
                metric_name,
            )
            for metric_name in DETECTION_METRICS
        }
        current_scores = train_scores.get(stage_name, {})
        logger.info(
            "Protocol Train Eval | stage %s | avg acc %s | f1 %s | ap %s | auc %s | current acc %s | f1 %s | ap %s | auc %s",
            stage_id,
            self._format_metric_value(avg_scores["accuracy"]),
            self._format_metric_value(avg_scores["f1"]),
            self._format_metric_value(avg_scores["ap"]),
            self._format_metric_value(avg_scores["auc"]),
            self._format_metric_value(current_scores.get("accuracy")),
            self._format_metric_value(current_scores.get("f1")),
            self._format_metric_value(current_scores.get("ap")),
            self._format_metric_value(current_scores.get("auc")),
        )

    def _ensure_current_base_matrix_eval(self, stage_metrics):
        base_stage_id = self._base_stage_id()

        current_generators = self._protocol_generator_names()
        current_base_metric = next(
            (item for item in stage_metrics if item.stage_id == base_stage_id),
            None,
        )
        if current_base_metric is not None:
            matrix = current_base_metric.matrix_metrics_by_generator
            if matrix and all(name in matrix for name in current_generators):
                return stage_metrics

        logger.info(
            "Evaluating loaded base checkpoint on full current protocol matrix"
        )
        stage_name = self.protocol_generator_order[base_stage_id]["generator_name"]
        base_metric = self._evaluate_protocol_stage(
            base_stage_id,
            include_full_matrix=True,
        )
        self._log_protocol_eval(base_metric, stage_name)
        stage_metrics = [
            item for item in stage_metrics if item.stage_id != base_stage_id
        ]
        stage_metrics.append(base_metric)
        stage_metrics.sort(key=lambda item: item.stage_id)
        return stage_metrics

    def _run_base_stage(self, stage_metrics, samples_cnt, num_report, report_period):
        base_stage_id = self._base_stage_id()

        stage_name = self.protocol_generator_order[base_stage_id]["generator_name"]
        logger.info("\n")
        logger.info("#" * 50)
        logger.info(
            "# Base Stage: %s | supervised epochs %s",
            stage_name,
            self.base_stage_epochs,
        )
        logger.info("#" * 50 + "\n")

        self.phase = "base"

        for epoch in range(self.base_stage_epochs):
            logger.info("Base epoch %s/%s", epoch + 1, self.base_stage_epochs)
            self.train_sampler.set_epoch(epoch)
            for batch in self.train_dataloader:
                if self._skip_empty_batch(batch, "base"):
                    continue
                images, labels, _idx = batch
                samples_cnt += images.size(0)
                loss, acc = self.online_step(images, labels)
                num_report = self._maybe_report_training(
                    samples_cnt,
                    loss,
                    acc,
                    num_report,
                    report_period,
                )
                sys.stdout.flush()

        self.after_base_stage_train(base_stage_id)
        self._evaluate_and_log_stage(base_stage_id, stage_metrics)
        self._save_base_checkpoint(stage_metrics, samples_cnt)
        return samples_cnt, num_report

    def _run_protocol_loop(self):
        logger.info(
            "[2] Base stage training followed by online continual learning (%s stages, binary labels)",
            self.protocol_stage_count,
        )
        online_samples_cnt = 0
        num_report = 2000
        report_period = 500
        stage_metrics = [
            self._stage_metric_from_payload(payload)
            for payload in self._loaded_base_stage_metrics_payload
        ]
        stream_metrics = []
        samples_cnt = int(self._loaded_base_samples_seen)
        while num_report <= samples_cnt:
            num_report += report_period

        if self._base_checkpoint_loaded:
            logger.info(
                "Skipping supervised base stage because a reusable base checkpoint was loaded."
            )
            stage_metrics = self._ensure_current_base_matrix_eval(stage_metrics)
        else:
            samples_cnt, num_report = self._run_base_stage(
                stage_metrics,
                samples_cnt,
                num_report,
                report_period,
            )

        self.phase = "stream"
        online_stage_ids = self._online_stage_ids()
        if not online_stage_ids:
            logger.info("No online continual stages remain after base stage.")

        self._run_continuous_online_stream(
            online_stage_ids, stage_metrics, stream_metrics, samples_cnt,
            online_samples_cnt, num_report, report_period,
        )
        self.phase = "done"
        self._save_protocol_summary(stage_metrics, stream_metrics)

    def _run_continuous_online_stream(
        self,
        online_stage_ids,
        stage_metrics,
        stream_metrics,
        samples_cnt,
        online_samples_cnt,
        num_report,
        report_period,
    ):
        """Run one learner-blind stream while retaining evaluator checkpoints."""
        if not online_stage_ids:
            return

        online_stage_indices = {
            int(stage_id): list(self.train_dataset.stage_indices.get(int(stage_id), []))
            for stage_id in online_stage_ids
        }
        stream_sampler = ManifestStreamSampler(
            self.online_iter_dataset,
            online_stage_indices,
            seed=self.rnd_seed,
            stage_blurry_n=getattr(self, "stage_blurry_n", 100),
            stage_blurry_m=getattr(self, "stage_blurry_m", 0),
        )
        stream_loader = DataLoader(
            self.online_iter_dataset,
            batch_size=self.batchsize,
            sampler=stream_sampler,
            pin_memory=False,
            num_workers=self.n_worker,
            persistent_workers=self.n_worker > 0,
            collate_fn=_collate_online_stream,
        )
        self.online_before_stream()

        checkpoint_offsets = [
            (int(stream_sampler.stage_end_offsets[int(stage_id)]), int(stage_id))
            for stage_id in online_stage_ids
        ]
        checkpoint_pos = 0
        consumed_slots = 0
        for batch, slots in stream_loader:
            if not self._skip_empty_batch(batch, "continuous_online_stream"):
                images, labels, _idx = batch
                loss, acc = self.online_step(images, labels)
                batch_count = int(images.size(0))
                online_samples_cnt += batch_count
                samples_cnt += batch_count
                self.online_samples_seen = online_samples_cnt
                num_report = self._maybe_report_training(
                    samples_cnt, loss, acc, num_report, report_period,
                )
                self._maybe_run_stream_eval(stream_metrics)
                sys.stdout.flush()

            # The evaluator counts unreadable rows as scheduled slots. Only
            # decoded images enter learner updates, and no batch is split.
            consumed_slots += slots
            while (
                checkpoint_pos < len(checkpoint_offsets)
                and consumed_slots >= checkpoint_offsets[checkpoint_pos][0]
            ):
                nominal_offset, stage_id = checkpoint_offsets[checkpoint_pos]
                logger.info(
                    "Evaluator checkpoint %s/%s at online sample %s "
                    "(nominal offset %s; learner state unchanged)",
                    checkpoint_pos + 1,
                    len(checkpoint_offsets),
                    online_samples_cnt,
                    nominal_offset,
                )
                self._evaluate_and_log_stage(stage_id, stage_metrics)
                checkpoint_pos += 1

        if checkpoint_pos != len(checkpoint_offsets):
            raise RuntimeError(
                f"Continuous stream ended after {checkpoint_pos}/{len(checkpoint_offsets)} "
                "evaluator checkpoints."
            )

    def _save_protocol_summary(self, stage_metrics, stream_metrics):
        exposure_by_generator = self.protocol_exposure_by_generator
        metrics = compute_online_metrics(stage_metrics, exposure_by_generator)
        generator_order = self._protocol_generator_names()
        summary = {
            "metrics_schema_version": PROTOCOL_METRICS_SCHEMA_VERSION,
            "stage_metrics": [
                self._protocol_metric_payload(item)
                for item in stage_metrics
            ],
            "stream_metrics": stream_metrics,
            "metrics": metrics,
            "exposure_by_generator": exposure_by_generator,
            "protocol_matrix": build_protocol_metric_matrix(
                stage_metrics,
                generator_order,
                exposure_by_generator,
            ),
            "final_summary": compute_protocol_matrix_summary(
                stage_metrics,
                generator_order,
                exposure_by_generator,
            ),
        }
        summary["method_diagnostics"] = self._method_summary_payload()
        output_path = os.path.join(self.log_dir, f"seed_{self.rnd_seed}_ocl_metrics.json")
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        logger.info("Saved protocol metrics to %s", output_path)

    def _expected_training_samples(self):
        sampler_indices = self.train_sampler.stage_indices
        base = len(sampler_indices[self._base_stage_id()]) * self.base_stage_epochs
        return base + sum(len(sampler_indices[stage]) for stage in self._online_stage_ids())

    def _evaluate_protocol_stage(
        self,
        stage_id: int,
        *,
        include_full_matrix: bool = False,
        seen_generators=None,
    ) -> StageMetrics:
        self.model.eval()
        if seen_generators is None:
            seen_generators = self._seen_protocol_generators(stage_id)
        current_generator = self.protocol_generator_order[stage_id]["generator_name"]
        stage_generators = getattr(self.train_dataset, "stage_generators", {}).get(stage_id, [])

        eval_generators = (
            self._protocol_generator_names()
            if include_full_matrix
            else seen_generators
        )
        eval_scores = {}
        for generator_name in eval_generators:
            if generator_name not in self.test_dataset.internal_slices:
                continue
            eval_scores[generator_name] = self._evaluate_protocol_slice(
                self.test_dataset.internal_slices[generator_name]
            )
        if include_full_matrix:
            logger.info(
                "Protocol Matrix Eval | stage %s | evaluated %s generator slices",
                stage_id,
                len(eval_scores),
            )
            internal_scores = {
                generator_name: eval_scores[generator_name]
                for generator_name in seen_generators
                if generator_name in eval_scores
            }
            matrix_scores = eval_scores
        else:
            internal_scores = eval_scores
            matrix_scores = {}

        return StageMetrics(
            stage_id=stage_id,
            internal_metrics_by_generator=internal_scores,
            external_metrics_by_subset={},
            new_generators=(
                [current_generator] if current_generator in stage_generators else []
            ),
            matrix_metrics_by_generator=matrix_scores,
        )

    def run(self):
        self.device = self._resolve_device(0)
        self._init_file_logging()
        try:
            if self.rnd_seed is not None:
                random.seed(self.rnd_seed)
                np.random.seed(self.rnd_seed)
                torch.manual_seed(self.rnd_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed(self.rnd_seed)
                    torch.cuda.manual_seed_all(self.rnd_seed)
                cudnn.deterministic = True
                logger.info("Training seed %s, deterministic cuDNN enabled", self.rnd_seed)
            cudnn.benchmark = False
            self.setup_dataset()
            self.total_samples = len(self.train_dataset)
            self.total_training_samples = self._expected_training_samples()
            self.setup_model()

            self._load_base_checkpoint_if_requested()
            self._run_protocol_loop()
        finally:
            self._close_file_logging()

    def add_new_class(self, class_name):
        for label in class_name:
            value = label.item()
            if value not in self.exposed_classes:
                self.exposed_classes.append(value)
        self.mask[:len(self.exposed_classes)] = 0

    def report_training(self, sample_num, train_loss, train_acc):
        fallback_total = getattr(self, "total_samples", sample_num)
        total_training_samples = max(int(getattr(self, "total_training_samples", fallback_total)), sample_num)
        elapsed = time.time() - self.start_time
        remaining = max(total_training_samples - sample_num, 0)
        eta_seconds = int(elapsed * remaining / sample_num) if sample_num > 0 else 0
        logger.info(
            f"Train | Sample # {sample_num} | train_loss {train_loss:.4f} | train_acc {train_acc:.4f} | "
            f"lr {self.optimizer.param_groups[0]['lr']:.6f} | "
            f"Num_Classes {len(self.exposed_classes)} | "
            f"running_time {datetime.timedelta(seconds=int(elapsed))} | "
            f"ETA {datetime.timedelta(seconds=eta_seconds)}"
        )
