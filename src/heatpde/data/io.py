"""Load thermistor recordings.

Filenames look like "7V 10s Al 4.1 dark.csv": voltage, period, material, run id, tag.
Material and tag are optional, and the material can also come from the parent folder.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[3] / "Data"

N_METADATA_LINES = 3

MATERIAL_ALIASES = {
    "al": "aluminium",
    "aluminium": "aluminium",
    "aluminum": "aluminium",
    "brass": "brass",
    "steel": "steel",
    "copper": "copper",
    "cu": "copper",
}

_NUM = r"\d+(?:\.\d+)?"
_FILENAME_RE = re.compile(
    rf"^(?P<voltage>{_NUM})V\s+(?P<period>{_NUM})s"
    r"(?:\s+(?P<material>[A-Za-z]+))?"
    rf"\s+(?P<run_id>{_NUM})"
    r"(?:\s+(?P<tag>.+))?$"
)


@dataclass(frozen=True)
class RunInfo:
    path: Path
    voltage: float | None = None  # V
    period: float | None = None  # s
    material: str | None = None
    run_id: str | None = None  # string so 2.10 and 2.1 stay different
    tag: str | None = None
    label: str | None = None  # material from the filename, can be wrong
    alpha: float | None = None  # m^2/s, set by assign_materials

    @property
    def is_drive_run(self) -> bool:
        """False for calibration files (Noise and warmup)."""
        return self.period is not None


@dataclass
class Run:
    info: RunInfo
    started: datetime | None
    polling_ms: float | None
    comments: str
    data: pd.DataFrame  # timestamp, voltage, current, thermistor_0 to 7

    @property
    def t(self) -> np.ndarray:
        return self.data["timestamp"].to_numpy()

    @property
    def temps(self) -> np.ndarray:
        return self.data[self.thermistor_columns].to_numpy()

    @property
    def thermistor_columns(self) -> list[str]:
        return [c for c in self.data.columns if c.startswith("thermistor_")]


def _canonical_material(name: str | None) -> str | None:
    if name is None:
        return None
    return MATERIAL_ALIASES.get(name.lower(), name.lower())


def parse_run_info(path: str | Path) -> RunInfo:
    path = Path(path)
    m = _FILENAME_RE.match(path.stem.strip())
    if m is None:
        return RunInfo(path=path)

    material = m["material"]
    if material is None and path.parent.name.lower() in MATERIAL_ALIASES:
        material = path.parent.name

    tag = m["tag"]
    material = _canonical_material(material)
    return RunInfo(
        path=path,
        voltage=float(m["voltage"]),
        period=float(m["period"]),
        material=material,
        run_id=m["run_id"],
        tag=tag.strip().lower() if tag else None,
        label=material,
    )


def _read_metadata(path: Path) -> dict[str, str]:
    meta = {}
    with path.open(encoding="utf-8") as f:
        for _ in range(N_METADATA_LINES):
            key, _, value = f.readline().strip().rstrip(",").partition(":")
            meta[key.strip()] = value.strip()
    return meta


def load_run(path: str | Path) -> Run:
    path = Path(path)
    meta = _read_metadata(path)

    started = meta.get("Date and Time")
    polling = re.match(_NUM, meta.get("Approximate Polling Time", ""))

    df = pd.read_csv(path, skiprows=N_METADATA_LINES)
    df.columns = [c.split("/")[0].strip() for c in df.columns]

    return Run(
        info=parse_run_info(path),
        started=datetime.fromisoformat(started) if started else None,
        polling_ms=float(polling[0]) if polling else None,
        comments=meta.get("Comments", ""),
        data=df,
    )


def list_runs(root: str | Path = DATA_DIR, *, include_calibration: bool = False) -> list[RunInfo]:
    infos = [parse_run_info(p) for p in Path(root).rglob("*.csv")]
    if not include_calibration:
        infos = [i for i in infos if i.is_drive_run]
    return sorted(
        infos,
        key=lambda i: (i.material or "", i.period or 0.0, i.run_id or "", i.tag or "", i.path),
    )
