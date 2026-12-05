import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import pandas as pd
import yaml

from stationwatch.config import load_config
from stationwatch.data import fingerprint, split_data
from stationwatch.registry import save_version
from stationwatch.tracking import best_run, code_version, log_run
from stationwatch.train import fit_model, score


def sweep(config, reports, save=False):
    train, validation, test = split_data(config.seed)
    data_hash = fingerprint(train)
    commit = code_version()
    run_path = Path(config.runs_dir) / "runs.jsonl"
    records = []

    def evaluate(settings, stage, baseline=False):
        model = fit_model(train, settings, baseline=baseline)
        metrics = score(model, validation, settings.threshold)
        record = {
            "stage": stage,
            **asdict(settings),
            "split_seed": config.seed,
            "fingerprint": data_hash,
            "commit": commit,
            **metrics,
        }
        log_run(run_path, record)
        records.append(record)
        return model, record, metrics

    _, _, baseline = evaluate(config, "baseline", baseline=True)
    candidates = [
        replace(config, model_type="logistic", logistic_c=c)
        for c in dict.fromkeys((0.1, config.logistic_c, 10.0, 0.01))
    ][:3] + [
        replace(config, model_type="forest", forest_depth=depth)
        for depth in dict.fromkeys((3, config.forest_depth, 10, 12))
    ][:3]
    trials = [evaluate(settings, "sweep") for settings in candidates]
    top = best_run([trial[1] for trial in trials])
    tied = [
        index
        for index, (_, record, _) in enumerate(trials)
        if top["average_precision"] - record["average_precision"] <= 0.003
    ]
    # Within 0.003 AP, prefer the configured model family, then higher AP.
    winner_index = min(
        tied,
        key=lambda index: (
            candidates[index].model_type != config.model_type,
            -trials[index][1]["average_precision"],
        ),
    )
    chosen = candidates[winner_index]
    model, _, validation_metrics = trials[winner_index]
    seed_scores = {config.seed: validation_metrics["average_precision"]}
    for offset in (1, 2):
        seed = (config.seed + offset) % 2**32
        _, _, metrics = evaluate(replace(chosen, seed=seed), "seed_repeat")
        seed_scores[seed] = metrics["average_precision"]
    test_metrics = score(model, test, chosen.threshold)
    final = {
        "selection_metric": "average_precision",
        "tie_tolerance": 0.003,
        "tied_candidates": [asdict(candidates[index]) for index in tied],
        "settings": asdict(chosen),
        "split_seed": config.seed,
        "fingerprint": data_hash,
        "baseline_validation": baseline,
        "validation": validation_metrics,
        "validation_by_seed": seed_scores,
        "validation_mean": mean(seed_scores.values()),
        "validation_range": [min(seed_scores.values()), max(seed_scores.values())],
        "test": test_metrics,
    }
    reports.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(reports / "results.csv", index=False)
    (reports / "final.json").write_text(
        json.dumps(final, indent=2) + "\n", encoding="utf-8"
    )
    if save:
        alternative = max(
            (
                index
                for index, settings in enumerate(candidates)
                if settings.model_type != chosen.model_type
            ),
            key=lambda index: trials[index][1]["average_precision"],
        )
        comparison, _, comparison_metrics = trials[alternative]
        common = {
            "fingerprint": data_hash,
            "split_seed": config.seed,
            "commit": commit,
            "baseline": baseline,
        }
        for fitted, metadata in (
            (
                comparison,
                {
                    "settings": asdict(candidates[alternative]),
                    "validation": comparison_metrics,
                },
            ),
            (
                model,
                {
                    "settings": asdict(chosen),
                    "validation": validation_metrics,
                    "validation_by_seed": seed_scores,
                    "test": test_metrics,
                },
            ),
        ):
            print(
                f"Saved {save_version(config.versions_dir, fitted, common | metadata)}"
            )
    print(f"Wrote experiment results to {reports}")


def main():
    parser = argparse.ArgumentParser(description="Run the StationWatch experiments.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--save-versions", action="store_true")
    for name, kind in (
        ("seed", int),
        ("model-type", str),
        ("logistic-c", float),
        ("forest-depth", int),
        ("threshold", float),
        ("runs-dir", str),
        ("versions-dir", str),
    ):
        parser.add_argument(f"--{name}", type=kind)
    args = vars(parser.parse_args())
    path, reports, save = (
        args.pop(key) for key in ("config", "reports", "save_versions")
    )
    try:
        config = load_config(
            path, {key: value for key, value in args.items() if value is not None}
        )
        sweep(config, reports, save)
    except (ValueError, OSError, yaml.YAMLError) as error:
        parser.exit(2, f"StationWatch: {error}\n")


if __name__ == "__main__":
    main()
