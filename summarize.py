"""Summarize completed RACE runs on GenStream."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, pstdev

from utils.experiment import PROTOCOLS, protocol_sources


METRICS = ("ap", "accuracy")
COLUMNS = ("final_ap", "average_ap", "final_accuracy", "average_accuracy")


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def metric_value(value, location):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"Missing or invalid score at {location}")
    return value


def online_run(directory, *, overhead=False):
    metadata = read_json(directory / "experiment.json")
    method, size, seed = (metadata[key] for key in ("method", "protocol", "seed"))
    if method != "race" or size not in PROTOCOLS:
        raise ValueError(f"Expected a RACE run on a supported GenStream protocol in {directory}")
    sources = protocol_sources(size)
    result = read_json(directory / f"seed_{seed}_ocl_metrics.json")
    matrix = result["protocol_matrix"]
    stages = list(range(len(sources)))
    if matrix["generator_order"] != sources or matrix["stage_ids"] != stages:
        raise ValueError(f"Source order or stage coverage does not match GenStream-{size} in {directory}")
    rows = defaultdict(dict)
    for record in matrix["records"]:
        stage, source = record["stage_id"], record["generator_name"]
        if stage not in stages or source not in sources or source in rows[stage]:
            raise ValueError(f"Unexpected or duplicate stage/source record in {directory}")
        rows[stage][source] = record
    results = {metric: [] for metric in METRICS}
    for stage in stages:
        records = rows[stage]
        if set(records) != set(sources):
            raise ValueError(f"Incomplete stage {stage} in {directory}")
        seen = [record for record in records.values() if record["seen"] is True]
        if not seen or (stage == stages[-1] and len(seen) != len(sources)):
            raise ValueError(f"Incomplete observed source set at stage {stage} in {directory}")
        for metric in METRICS:
            scores = [metric_value(record[metric], f"{directory} stage {stage} {metric}") for record in seen]
            results[metric].append(mean(scores))
    metrics = {}
    for metric, stage_scores in results.items():
        metrics[f"final_{metric}"] = stage_scores[-1]
        metrics[f"average_{metric}"] = mean(stage_scores)
    if overhead:
        diagnostics = result.get("method_diagnostics", {})
        if not diagnostics.get("stream_finished"):
            raise ValueError(f"Missing completed RACE stream diagnostics in {directory}")
        experts = diagnostics["residual_expert_count"]
        head_sizes = diagnostics["residual_expert_parameters"]
        if len(head_sizes) != experts:
            raise ValueError(f"Residual expert count and head sizes disagree in {directory}")
        metrics.update(
            experts=experts,
            expert_parameters=sum(head_sizes) + experts,  # One learned alpha per residual head.
            replay_values=diagnostics["replay"]["size"] * diagnostics["selected_feature_dim"],
        )
    return method, size, seed, metrics


def table_cell(values):
    if not values:
        return "—"
    value = f"{100 * mean(values):.2f}"
    if len(values) > 1:
        value += f" ± {100 * pstdev(values):.2f}"
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("runs", type=Path, nargs="+", help="One or more RACE run directories.")
    parser.add_argument("--overhead", action="store_true", help="Print per-run expert and replay counts for Table 4.")
    args = parser.parse_args(argv)
    groups = defaultdict(dict)
    for path in args.runs:
        if not path.is_dir():
            parser.error(f"expected a RACE run directory: {path}")
        method, protocol, seed, scores = online_run(path, overhead=args.overhead)
        group = groups[protocol]
        if seed in group:
            raise ValueError(f"Duplicate seed {seed} for {method} on GenStream-{protocol}")
        group[seed] = scores

    if args.overhead:
        print("| Protocol | Seed | Residual experts | Expert parameters (M) | Replay feature values (M) |")
        print("| --- | ---: | ---: | ---: | ---: |")
        for protocol, runs in sorted(groups.items()):
            for seed, run in sorted(runs.items()):
                print(f"| GenStream-{protocol} | {seed} | {run['experts']} | "
                      f"{run['expert_parameters'] / 1e6:.3f} | {run['replay_values'] / 1e6:.3f} |")
        return

    print("| Method | Protocol | Seeds | Final AP | Average AP | Final accuracy | Average accuracy |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: |")
    for protocol, runs in sorted(groups.items()):
        seeds = ", ".join(str(seed) for seed in sorted(runs))
        cells = [table_cell([run[key] for run in runs.values() if key in run]) for key in COLUMNS]
        row = ["race", f"GenStream-{protocol}", seeds, *cells]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
