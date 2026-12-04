"""Load original, unsampled flow rows and preserve their scenario provenance."""

from hashlib import file_digest
import json
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd

CLASSES = ("Benign", "DDoS", "DoS", "MITM", "MQTT", "Recon")
BUNDLED_ARCHIVE_SHA256 = "037d0a76de0542ceed2de99aefffdd76560a1483d010eba22e487b887cdef5f9"
METADATA = {
    "Flow ID", "Flow_ID", "Src IP", "Dst IP", "Source IP", "Destination IP",
    "Timestamp", "Label", "Attack Name", "SimillarHTTP",
}
VIEW_KEYWORDS = {
    "Time": ("iat", "duration", "active", "idle", "time"),
    "Volume": ("length", "byte", "size", "packet"),
    "Flags": ("flag", "urg", "psh", "ece", "cwr", "rst", "syn", "fin", "ack"),
    "Network": ("port", "proto", "ttl", "window", "header", "down", "up", "flow", "seg"),
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def bundled_archive(archive):
    """Use the local ZIP or assemble it from the files tracked in Git."""
    if archive.is_file():
        return archive

    parts = [archive.with_suffix(f".zip.part{number:02d}") for number in range(1, 4)]
    for part in parts:
        if not part.is_file():
            raise FileNotFoundError(f"Missing dataset part {part}. Restore it from Git or supply --archive.")

    temporary = NamedTemporaryFile(dir=archive.parent, suffix=".tmp", delete=False)
    path = Path(temporary.name)
    try:
        with temporary:
            for part in parts:
                with part.open("rb") as source:
                    copyfileobj(source, temporary, length=1024 * 1024)
        if digest(path) != BUNDLED_ARCHIVE_SHA256:
            raise ValueError("The assembled dataset SHA-256 does not match the recorded experiment archive.")
        path.replace(archive)
    finally:
        path.unlink(missing_ok=True)
    return archive


def feature_views(columns):
    views = {view: [] for view in (*VIEW_KEYWORDS, "Other")}
    for index, column in enumerate(columns):
        view = next(
            (name for name, words in VIEW_KEYWORDS.items()
             if any(word in column.lower() for word in words)), "Other"
        )
        views[view].append(index)
    return {view: indices for view, indices in views.items() if indices}


def load_dataset(archive, cache):
    archive_hash = digest(archive)
    directory = cache / "float32-v1" / archive_hash
    manifest_path = directory / "dataset.json"
    if not manifest_path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        matrix_path = directory / "features.bin"
        matrix_temp = matrix_path.with_suffix(f".{os.getpid()}.tmp")
        manifest_temp = manifest_path.with_suffix(f".{os.getpid()}.tmp")
        with ZipFile(archive) as source:
            members = sorted((n for n in source.namelist() if n.endswith(".csv")),
                             key=lambda n: Path(n).stem)
            if not members:
                raise ValueError("The archive contains no scenario CSV files")
            scenarios = [Path(member).stem for member in members]
            if len(set(scenarios)) != len(scenarios):
                raise ValueError("Scenario names must be unique")
            label_ids = [CLASSES.index(name.split()[0]) for name in scenarios]
            columns = set()
            for member in members:
                with source.open(member) as stream:
                    columns.update(pd.read_csv(stream, nrows=0).columns)
            columns = sorted(c for c in columns - METADATA if not c.startswith("Unnamed:"))

            sizes = []
            with matrix_temp.open("wb") as matrix:
                for member in members:
                    count = 0
                    with source.open(member) as stream:
                        chunks = pd.read_csv(
                            stream, chunksize=100_000, usecols=lambda c: c in columns,
                            dtype=np.float32,
                        )
                        for chunk in chunks:
                            values = chunk.reindex(columns=columns).to_numpy(dtype=np.float32, copy=True)
                            np.nan_to_num(values, copy=False, posinf=0, neginf=0)
                            values.tofile(matrix)
                            count += len(chunk)
                    sizes.append(count)
                    print(f"Loaded {Path(member).stem}: {count:,} rows", flush=True)
        manifest = {
            "archive_sha256": archive_hash, "classes": list(CLASSES), "columns": columns,
            "scenarios": [
                {"name": name, "class_id": label, "n": count}
                for name, label, count in zip(scenarios, label_ids, sizes)
            ],
        }
        # Publish the manifest only after the matrix is complete.
        matrix_temp.replace(matrix_path)
        manifest_temp.write_text(json.dumps(manifest, indent=2) + "\n")
        manifest_temp.replace(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    sizes = [scenario["n"] for scenario in manifest["scenarios"]]
    columns = manifest["columns"]
    matrix_path = directory / "features.bin"
    expected_bytes = sum(sizes) * len(columns) * np.dtype(np.float32).itemsize
    if matrix_path.stat().st_size != expected_bytes:
        raise ValueError(f"Invalid cached matrix size: remove {directory} and retry")
    x = np.memmap(matrix_path, dtype=np.float32, mode="r", shape=(sum(sizes), len(columns)))
    groups = np.repeat(np.arange(len(sizes), dtype=np.int16), sizes)
    labels = np.array([s["class_id"] for s in manifest["scenarios"]], dtype=np.int32)
    return x, labels[groups], groups, manifest
