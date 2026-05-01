from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def normalize_symbol(value: object) -> str:
    text = str(value).strip()
    if not text:
        return text
    if "." not in text and len(text) >= 8:
        text = f"{text[:6]}.{text[6:]}"
    code, _, market = text.partition(".")
    return f"{code.zfill(6)}.{market.upper()}" if market else code.zfill(6)


def normalize_price_frame(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    if "instrument" not in df.columns:
        if "stock_code" in df.columns:
            df["instrument"] = df["stock_code"]
        elif "symbol" in df.columns:
            df["instrument"] = df["symbol"]
        else:
            raise ValueError("price frame requires instrument, stock_code, or symbol column")

    if "date" not in df.columns:
        if "datetime" in df.columns:
            df["date"] = df["datetime"]
        else:
            raise ValueError("price frame requires date or datetime column")

    df["instrument"] = df["instrument"].map(normalize_symbol)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "preclose",
        "volume",
        "money",
        "vwap",
        "change",
        "change_ratio",
        "huanshoulv",
        "mktcap",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.sort_values(["instrument", "date"]).reset_index(drop=True)


def _iter_csv_files(csv_dir: Path, max_files: int | None = None) -> Iterable[Path]:
    files = sorted(Path(csv_dir).glob("*.csv"))
    return files if max_files is None else files[:max_files]


def load_price_csv_dir(csv_dir: str | Path, max_files: int | None = None) -> pd.DataFrame:
    path = Path(csv_dir)
    if not path.exists():
        raise FileNotFoundError(f"CSV directory does not exist: {path}")

    frames: list[pd.DataFrame] = []
    for file in _iter_csv_files(path, max_files=max_files):
        frames.append(pd.read_csv(file))

    if not frames:
        return pd.DataFrame()

    return normalize_price_frame(pd.concat(frames, ignore_index=True))
