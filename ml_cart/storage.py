"""Read source files and publish complete experiment result files."""

import csv
import hashlib
import io
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class SourceSnapshot:
    path: str
    sha256: str


def read_dataset(path: Path) -> tuple[pd.DataFrame, SourceSnapshot]:
    contents = path.read_bytes()
    metadata = SourceSnapshot(str(path.resolve()), hashlib.sha256(contents).hexdigest())
    frame = pd.read_csv(io.BytesIO(contents))
    # pandas renames duplicate headers; restore them so the contract can reject them.
    header = next(csv.reader(io.StringIO(contents.decode("utf-8-sig"))), [])
    if len(header) == len(frame.columns):
        frame.columns = header
    return frame, metadata


def implementation_digest() -> str:
    """Identify the executed Python sources, including uncommitted changes."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def save_preparation(report: dict, directory: Path) -> Path:
    path = directory / "preparation.json"
    write_text_atomic(path, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return path


def read_trials(directory: Path) -> list[dict]:
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("trial-*.json"))
    ]
    if not records:
        raise ValueError(f"{directory} 裡沒有 trial 結果，請先執行 run")
    return records


def write_text_atomic(path: Path, contents: str) -> None:
    """Publish a complete file, including when the same trial is run again."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            file.write(contents)
            file.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def save_trial(result: dict, directory: Path) -> Path:
    identity = {
        "data_sha256": result["data"]["sha256"],
        "settings": result["settings"],
        "versions": result["versions"],
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    settings = result["settings"]
    filename = (
        f"trial-depth-{settings['max_depth']}-split-{settings['min_samples_split']}"
        f"-seed-{settings['inner_seed']}-{digest}.json"
    )
    path = directory / filename
    write_text_atomic(path, json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return path


def save_summary(table: pd.DataFrame, directory: Path) -> Path:
    path = directory / "summary.csv"
    write_text_atomic(path, table.to_csv(index=False))
    return path
