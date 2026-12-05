import math
import os

import gradio as gr
import pandas as pd

from bike_data import FEATURES
from stationwatch.registry import load_version

# Bounds cover the simulated data and rule out impossible dock and bike counts.
FIELDS = (
    ("Hour", 5, 22, True),
    ("Weekday (Monday = 0)", 0, 6, True),
    ("Temperature (°C)", -50, 60, False),
    ("Rain (mm)", 0, 100, False),
    ("Dock capacity", 1, 35, True),
    ("Bikes now", 0, 35, True),
    ("Nearby event (0 or 1)", 0, 1, True),
    ("Minutes since restock", 0, 719, True),
)


def predict(model, threshold, *values):
    for (label, lower, upper, integer), value in zip(FIELDS, values, strict=True):
        if value is None:
            return f"Enter a value for {label}."
        if not math.isfinite(value) or not lower <= value <= upper:
            return f"{label} must be between {lower} and {upper}."
        if integer and value != int(value):
            return f"{label} must be a whole number."
    if values[5] > values[4]:
        return "Bikes now cannot exceed dock capacity."
    row = pd.DataFrame([values], columns=FEATURES)
    probability = model.predict_proba(row)[0, 1]
    warning = (
        "Warning: check this station."
        if probability >= threshold
        else "Below warning threshold."
    )
    return f"{probability:.1%} chance of running empty in the next hour. {warning}"


def create_app(model, metadata):
    def station_risk(*values):
        return predict(model, metadata["settings"]["threshold"], *values)

    return gr.Interface(
        fn=station_risk,
        inputs=[gr.Number(label=label) for label, *_ in FIELDS],
        outputs=gr.Textbox(label="Next-hour estimate"),
        title="StationWatch",
        description=(
            f"Using model {metadata['version']}. Enter the current station conditions."
        ),
        api_name="predict",
        analytics_enabled=False,
    )


def main():
    try:
        model, metadata = load_version(
            os.getenv("MODEL_ROOT", "registry"), os.getenv("MODEL_VERSION", "v0002")
        )
    except (ValueError, OSError) as error:
        raise SystemExit(f"StationWatch: {error}") from None
    print(
        f"StationWatch {metadata['version']} starting at http://127.0.0.1:7860",
        flush=True,
    )
    create_app(model, metadata).launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
