from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def json_ready(value: Any) -> Any:
    if is_dataclass(value):
        return json_ready(asdict(value))
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float):
        return value if value == value and value not in {float("inf"), float("-inf")} else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_fingerprint(frame: pd.DataFrame, columns: list[str] | None = None, sample_rows: int = 1024) -> dict[str, Any]:
    if frame.empty:
        return {"rows": 0, "columns": list(frame.columns), "sha256": None}
    selected = frame[columns] if columns else frame
    sampled = selected.head(sample_rows).copy()
    csv_bytes = sampled.to_csv(index=False).encode("utf-8")
    return {
        "rows": int(len(frame)),
        "columns": list(selected.columns),
        "sample_rows": int(len(sampled)),
        "sha256": hashlib.sha256(csv_bytes).hexdigest(),
    }


def build_run_manifest(
    *,
    run_name: str,
    command: list[str] | None = None,
    config: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    artifacts: dict[str, str] | None = None,
    data_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return json_ready(
        {
            "run_name": run_name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version,
            "platform": platform.platform(),
            "command": command or sys.argv,
            "config": config or {},
            "metrics": metrics or {},
            "artifacts": artifacts or {},
            "data_fingerprint": data_fingerprint or {},
        }
    )


def write_run_manifest(output_dir: str | Path, manifest: dict[str, Any], filename: str = "run_manifest.json") -> str:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    manifest_path = path / filename
    manifest_path.write_text(json.dumps(json_ready(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
    return str(manifest_path)
