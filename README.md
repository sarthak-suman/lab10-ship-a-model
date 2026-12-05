# stationwatch: will this station run out of bikes?

Model card: [StationWatch v0002](registry/v0002/MODEL_CARD.md)  
Run: set `MODEL_ROOT=registry` and `MODEL_VERSION=v0002`, then run `python -m stationwatch.serve`.

## What it does

StationWatch estimates the chance that a bike-share station will run empty in the next hour. The app takes eight station and weather inputs and displays the estimate and a warning when it reaches the saved threshold.

## How to run it

Run these commands from the repository root.

```powershell
conda env create -f environment.yml
conda activate lab10-ship-a-model
python -m stationwatch.cli --config configs/base.yaml
$env:MODEL_ROOT = "registry"
$env:MODEL_VERSION = "v0002"
python -m stationwatch.serve
```

Use another terminal with the same environment active to run `python -m pytest` while the app is open. The sweep regenerates the two numerical reports. Its Git commit field records the revision used for the new run. The app check records a separate live session.

## Configuration

Settings are applied in this order, from lowest to highest priority: the defaults in `Config`, a YAML file, `STATIONWATCH_*` environment variables, then CLI options. For example, `--threshold 0.6` overrides `STATIONWATCH_THRESHOLD`. Run `python -m stationwatch.cli --help` to see all options. The base file sets up the submitted sweep. The forest file sets a forest preference for close results. See `.env.example` for the variable names and set them in your shell before starting a command.

## Data and split

The original `bike_data.py` generates 6,000 rows, including 1,509 run-outs. The stratified split uses seed 42 and produces 3,600 training, 1,200 validation and 1,200 test rows. The training fingerprint is the SHA-256 of the training rows, with their original indices, in CSV form. Test rows are held until the model has been selected.

## Experiments

The majority baseline scored 0.252 average precision on validation. Three logistic regression settings and three random forest depths were evaluated on the same validation rows. The logistic settings were within 0.001 average precision of each other and the best forest scored 0.738. Logistic regression at C=0.1 had the highest validation average precision, 0.762. A difference of 0.003 or less was treated as a practical tie. Within that band, the sweep prefers the configured family and then the higher score.

Repeating the selected settings with model seeds 42, 43 and 44 on the fixed split gave a mean of 0.762 and a range of 0.762 to 0.762. On test, the selected model scored 0.802 average precision, 85.5% accuracy, 76.7% precision and 60.9% recall. The threshold was 0.50. Find the run settings and scores in `reports/results.csv` and the final evaluation in `reports/final.json`. The local JSONL log under `runs/` also records the validation runs as they happen.

## Versions

- `v0001` is the best random forest from the sweep, with a maximum depth of 6 and validation results.
- `v0002` is the shipped logistic regression with C=0.1 and the held-out test results.

The sweep leaves the existing versions in place by default. Add `--save-versions` to publish a new pair of local versions. This creates new folders and preserves the existing ones. Only load model files you created and trust. Joblib files use pickle, which can execute code during loading. The recorded hash checks the file for changes since saving.

## Running the app

Use the PowerShell commands above to serve `v0002` from `registry`, then open `http://127.0.0.1:7860`. Both settings come from the shell. The startup line names the loaded version. See `reports/app_check.txt` for the checked inputs and responses.

## Tests

```powershell
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

The supplied generator is excluded from Ruff to preserve it byte for byte.

## Limitations

The data is simulated. The model has no station identifiers, live bike counts or van routing information. At the saved threshold it missed 118 test run-outs and raised 56 false alarms. A dispatcher still needs to decide whether the warning justifies sending a van.
