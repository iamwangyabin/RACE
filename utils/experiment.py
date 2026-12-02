"""RACE experiment settings and GenStream protocol paths."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = (10, 20, 30, 50)
INDEX = ROOT / "protocols" / "continual_index.parquet"
BBOX_FILENAME = "forgerynet_face_bboxes_all_generators.parquet"


def read_yaml(path):
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def protocol_path(size):
    if size not in PROTOCOLS:
        raise ValueError(f"Unsupported GenStream protocol: {size}")
    return ROOT / "protocols" / f"genstream-{size}.yaml"


def protocol_sources(size):
    return [item["name"] for item in read_yaml(protocol_path(size))["tasks"]]


def dataset_paths(data_root, index=None, face_bboxes=None):
    root = data_root.expanduser().resolve()
    index = (index or INDEX).expanduser().resolve()
    if face_bboxes is None:
        default_bboxes = root / BBOX_FILENAME
        face_bboxes = default_bboxes if default_bboxes.is_file() else None
    else:
        face_bboxes = face_bboxes.expanduser().resolve()
    return root, index, face_bboxes


def training_config(args):
    if args.method != "race":
        raise ValueError(f"Unsupported method: {args.method}")
    settings = read_yaml(ROOT / "configs" / "race.yaml")
    root, index, bboxes = dataset_paths(args.data_root, args.index, args.face_bboxes)
    settings.update(
        method=args.method,
        rnd_seed=args.seed,
        data_root=str(root),
        protocol_path=str(protocol_path(args.protocol)),
        index_path=str(index),
        image_column="image",
        face_bbox_path=str(bboxes) if bboxes else None,
        n_worker=args.workers,
        log_path=str(args.output.expanduser().resolve()),
        note=f"genstream-{args.protocol}/{args.method}/seed_{args.seed}",
        load_base_checkpoint=(
            str(args.base_checkpoint.expanduser().resolve()) if args.base_checkpoint else None
        ),
        save_base_checkpoint=args.save_base_checkpoint,
    )
    return settings
