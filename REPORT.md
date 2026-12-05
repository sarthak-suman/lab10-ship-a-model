# StationWatch handover

StationWatch gives dispatchers a one-hour warning that a station may run out of bikes. The version to run is `v0002`, a logistic regression model. In PowerShell, set `$env:MODEL_ROOT = "registry"` and `$env:MODEL_VERSION = "v0002"`, then start it with `python -m stationwatch.serve` from the repository root.

I used average precision to pick the model because about one in four station-hours ends in a run-out. The majority baseline reached 74.8% validation accuracy while missing all 302 run-outs. Its average precision was 0.252. I compared three logistic regression settings and three random forest depths on the same validation rows. The logistic settings scored between 0.7615 and 0.7624, close enough to treat as tied. I kept C=0.1 because it had the highest measured score within that group. The best forest scored 0.738.

With model seeds 42, 43 and 44 and the split held fixed, the selected settings had a mean validation average precision of 0.7624 and a range of 0.7624 to 0.7624. This measures repeatability on the same validation rows. I scored the test rows once after selection. The model reached 0.802 average precision and 85.5% accuracy. At the 0.50 warning threshold, it caught 184 of 302 run-outs, missed 118 and raised 56 false alarms. That means the app would miss almost four in ten run-outs in this test.

Run `python -m stationwatch.cli --config configs/base.yaml` to recreate the numerical reports. The run settings, training fingerprint and Git revision are recorded in `reports/results.csv`. The shipped version’s `metadata.json` in `registry/v0002` also lists the library versions and model hash.

The records come from a simulator. Real station patterns, severe weather, large events and van availability still need to be checked. A dispatcher can use a warning to review a station, alongside the live bike count and the time it would take to send a van.
