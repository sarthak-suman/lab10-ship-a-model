def make_card(metadata):
    settings = metadata["settings"]
    validation = metadata["validation"]
    baseline = metadata["baseline"]
    lines = [
        f"# StationWatch {metadata['version']}",
        "",
        "## Intended use",
        "Flag stations that may run empty in the next hour so a dispatcher can "
        "decide whether to send a van.",
        "",
        "## Model",
        f"The model type is {settings['model_type']}. The app issues a warning "
        f"at a probability of {settings['threshold']:.2f} or higher.",
        "",
        "## Data",
        "The supplied generator creates 6,000 simulated station-hours. "
        "The stratified train, validation and test split is 60/20/20.",
        f"Training fingerprint: `{metadata['fingerprint']}`.",
        "",
        "## Results",
        "| Validation measure | Majority baseline | This model |",
        "| --- | ---: | ---: |",
        f"| Average precision | {baseline['average_precision']:.3f} | "
        f"{validation['average_precision']:.3f} |",
        f"| Accuracy | {baseline['accuracy']:.3f} | {validation['accuracy']:.3f} |",
        f"| Recall | {baseline['recall']:.3f} | {validation['recall']:.3f} |",
        "",
    ]
    test = metadata.get("test")
    if test is None:
        lines.append(
            "This comparison model was evaluated on validation rows only. "
            f"It missed {validation['fn']} run-outs and raised "
            f"{validation['fp']} false alarms on validation."
        )
    else:
        lines.append(
            "The held-out test rows were scored once for the selected model. "
            f"Test average precision was {test['average_precision']:.3f}. "
            f"The model missed {test['fn']} run-outs and raised "
            f"{test['fp']} false alarms on test at the saved threshold."
        )
    lines.extend(
        [
            "",
            "## Limits",
            "The model has seen only simulated station-hours. Its performance on real "
            "stations, repeated observations of the same station, extreme weather and "
            "large events is untested. The score does not account for van availability "
            "or travel time.",
        ]
    )
    return "\n".join(lines) + "\n"
