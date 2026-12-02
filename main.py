"""Train RACE on a GenStream protocol."""

import argparse
import json
import logging.config
from pathlib import Path

from utils.experiment import PROTOCOLS, ROOT, training_config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--method", choices=("race",), default="race")
    parser.add_argument("--protocol", type=int, choices=PROTOCOLS, required=True)
    parser.add_argument("--data-root", type=Path, required=True, help="Root of the Arrow image store.")
    parser.add_argument("--index", type=Path, help="Override the bundled GenStream row index.")
    parser.add_argument("--face-bboxes", type=Path, help="Override the bbox file in the data root.")
    parser.add_argument("--seed", type=int, default=1, help="Seed for this single run.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--base-checkpoint", type=Path, help="Load a matching supervised base checkpoint.")
    parser.add_argument("--save-base-checkpoint", action="store_true")
    parser.add_argument("--print-config", action="store_true", help="Print settings without training.")
    args = parser.parse_args(argv)
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must fit an unsigned 32-bit integer")
    return args


def main(argv=None):
    args = parse_args(argv)
    config = training_config(args)
    if args.print_config:
        print(json.dumps(config, indent=2, sort_keys=True))
        return

    root = Path(config["data_root"])
    if not root.is_dir():
        raise FileNotFoundError(f"Arrow data root does not exist: {root}")
    for key in ("index_path", "face_bbox_path", "load_base_checkpoint"):
        if config[key] and not Path(config[key]).is_file():
            raise FileNotFoundError(f"{key} does not exist: {config[key]}")

    from methods import RACE
    from methods._trainer import _ensure_single_process_launch

    _ensure_single_process_launch()
    logging.config.fileConfig(ROOT / "configs" / "logging.conf")
    output_dir = Path(config["log_path"]) / config["note"]
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "experiment.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {"method": args.method, "protocol": args.protocol, "seed": args.seed, "settings": config},
            stream,
            indent=2,
            sort_keys=True,
        )
    RACE(**config).run()


if __name__ == "__main__":
    main()
