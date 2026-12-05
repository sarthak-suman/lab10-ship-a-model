import json
import platform
import re
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from stationwatch.card import make_card


def available_versions(root):
    return sorted(
        (
            path.name
            for path in Path(root).glob("v*")
            if path.is_dir() and re.fullmatch(r"v\d{4,}", path.name)
        ),
        key=lambda name: int(name[1:]),
    )


def save_version(root, model, metadata):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    libraries = {
        name: version(name)
        for name in (
            "numpy",
            "pandas",
            "scikit-learn",
            "scipy",
            "joblib",
            "PyYAML",
            "gradio",
        )
    }
    libraries["python"] = platform.python_version()
    with TemporaryDirectory(dir=root) as staging:
        package = Path(staging) / "package"
        package.mkdir()
        model_path = package / "model.joblib"
        joblib.dump(model, model_path, compress=3)
        saved = {
            **metadata,
            "library_versions": libraries,
            "model_sha256": sha256(model_path.read_bytes()).hexdigest(),
        }
        while True:
            versions = available_versions(root)
            number = int(versions[-1][1:]) + 1 if versions else 1
            saved["version"] = f"v{number:04d}"
            (package / "metadata.json").write_text(
                json.dumps(saved, indent=2) + "\n", encoding="utf-8"
            )
            (package / "MODEL_CARD.md").write_text(make_card(saved), encoding="utf-8")
            destination = root / saved["version"]
            try:
                package.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
            else:
                return destination


def load_version(root, name):
    versions = available_versions(root)
    requested = name
    if name == "latest" and versions:
        name = versions[-1]
    if name not in versions:
        choices = ", ".join(versions) or "none"
        raise ValueError(
            f"Model version {requested} is unavailable. Available: {choices}."
        )
    folder = Path(root) / name
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    raw_model = (folder / "model.joblib").read_bytes()
    if sha256(raw_model).hexdigest() != metadata["model_sha256"]:
        raise ValueError(f"Model hash mismatch for {name}.")
    return joblib.load(BytesIO(raw_model)), metadata
