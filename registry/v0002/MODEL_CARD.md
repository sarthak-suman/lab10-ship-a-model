# StationWatch v0002

## Intended use
Flag stations that may run empty in the next hour so a dispatcher can decide whether to send a van.

## Model
The model type is logistic. The app issues a warning at a probability of 0.50 or higher.

## Data
The supplied generator creates 6,000 simulated station-hours. The stratified train, validation and test split is 60/20/20.
Training fingerprint: `711ef4776f1f0585acb6e98044e2f826d136f63fbdaf37ce5582afb1eb31b37a`.

## Results
| Validation measure | Majority baseline | This model |
| --- | ---: | ---: |
| Average precision | 0.252 | 0.762 |
| Accuracy | 0.748 | 0.835 |
| Recall | 0.000 | 0.579 |

The held-out test rows were scored once for the selected model. Test average precision was 0.802. The model missed 118 run-outs and raised 56 false alarms on test at the saved threshold.

## Limits
The model has seen only simulated station-hours. Its performance on real stations, repeated observations of the same station, extreme weather and large events is untested. The score does not account for van availability or travel time.
