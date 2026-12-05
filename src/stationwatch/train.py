from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bike_data import FEATURES, TARGET


def fit_model(rows, config, baseline=False):
    if baseline:
        model = DummyClassifier(strategy="most_frequent")
    elif config.model_type == "logistic":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=config.logistic_c, random_state=config.seed),
        )
    else:
        model = RandomForestClassifier(
            n_estimators=100, max_depth=config.forest_depth, random_state=config.seed
        )
    return model.fit(rows[FEATURES], rows[TARGET])


def score(model, rows, threshold):
    actual = rows[TARGET]
    probabilities = model.predict_proba(rows[FEATURES])[:, 1]
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(actual, probabilities)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
