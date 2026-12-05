from hashlib import sha256

from sklearn.model_selection import train_test_split

from bike_data import TARGET, make_station_hours


def split_data(seed):
    rows = make_station_hours()
    train, holdout = train_test_split(
        rows, test_size=0.4, stratify=rows[TARGET], random_state=seed
    )
    validation, test = train_test_split(
        holdout, test_size=0.5, stratify=holdout[TARGET], random_state=seed
    )
    return train, validation, test


def fingerprint(rows):
    csv = rows.to_csv(index=True, lineterminator="\n")
    return sha256(csv.encode()).hexdigest()
