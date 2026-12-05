# StationWatch v0001

## Intended use
Flag stations that may run empty in the next hour so a dispatcher can decide whether to send a van.

## Model
The model type is forest. The app issues a warning at a probability of 0.50 or higher.

## Data
The supplied generator creates 6,000 simulated station-hours. The stratified train, validation and test split is 60/20/20.
Training fingerprint: `711ef4776f1f0585acb6e98044e2f826d136f63fbdaf37ce5582afb1eb31b37a`.

## Results
| Validation measure | Majority baseline | This model |
| --- | ---: | ---: |
| Average precision | 0.252 | 0.738 |
| Accuracy | 0.748 | 0.844 |
| Recall | 0.000 | 0.593 |

This comparison model was evaluated on validation rows only. It missed 123 run-outs and raised 64 false alarms on validation.

## Limits
The model has seen only simulated station-hours. Its performance on real stations, repeated observations of the same station, extreme weather and large events is untested. The score does not account for van availability or travel time.
