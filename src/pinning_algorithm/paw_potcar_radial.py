from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from .vasp_inputs import _fortran_float, _split_potcar_datasets, read_potcar


_FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?")


class PawRadialParseError(ValueError):
    pass


@dataclass(frozen=True)
class PawRadialDataset:
    index: int
    species: str
    nmax: int
    psdmax: float
    projector_l: np.ndarray
    qpaw_l0: np.ndarray
    qato: np.ndarray
    radial_grid: np.ndarray
    wps: np.ndarray
    wae: np.ndarray

    @property
    def channel_count(self) -> int:
        return int(self.projector_l.size)

    @property
    def delta_w(self) -> np.ndarray:
        return np.asarray(self.wae - self.wps, dtype=float)

    def summary(self) -> dict[str, object]:
        delta = self.delta_w
        return {
            "index": int(self.index),
            "species": self.species,
            "nmax": int(self.nmax),
            "psdmax": float(self.psdmax),
            "channel_count": int(self.channel_count),
            "projector_l": [int(x) for x in self.projector_l],
            "qpaw_l0_shape": [int(x) for x in self.qpaw_l0.shape],
            "qato_shape": [int(x) for x in self.qato.shape],
            "radial_grid_min": float(np.min(self.radial_grid)) if self.radial_grid.size else None,
            "radial_grid_max": float(np.max(self.radial_grid)) if self.radial_grid.size else None,
            "wps_shape": [int(x) for x in self.wps.shape],
            "wae_shape": [int(x) for x in self.wae.shape],
            "delta_w_abs_max": float(np.max(np.abs(delta))) if delta.size else 0.0,
            "finite": bool(
                np.all(np.isfinite(self.qpaw_l0))
                and np.all(np.isfinite(self.qato))
                and np.all(np.isfinite(self.radial_grid))
                and np.all(np.isfinite(self.wps))
                and np.all(np.isfinite(self.wae))
            ),
        }


@dataclass(frozen=True)
class PawRadialData:
    path: Path
    datasets: tuple[PawRadialDataset, ...]

    def summary(self) -> dict[str, object]:
        return {
            "path": str(self.path.resolve()),
            "dataset_count": int(len(self.datasets)),
            "datasets": [dataset.summary() for dataset in self.datasets],
        }


class _LineCursor:
    def __init__(self, lines: list[str], *, dataset_index: int) -> None:
        self.lines = lines
        self.index = 0
        self.dataset_index = int(dataset_index)

    def find_exact(self, text: str) -> None:
        target = text.strip().lower()
        while self.index < len(self.lines):
            if self.lines[self.index].strip().lower() == target:
                self.index += 1
                return
            self.index += 1
        raise PawRadialParseError(f"Dataset {self.dataset_index}: could not find {text!r}.")

    def next_nonempty_line(self) -> str:
        while self.index < len(self.lines):
            line = self.lines[self.index].strip()
            self.index += 1
            if line:
                return line
        raise PawRadialParseError(f"Dataset {self.dataset_index}: unexpected end of POTCAR dataset.")

    def expect_label(self, first_char: str, label: str) -> str:
        line = self.next_nonempty_line()
        if not line.lower().startswith(first_char.lower()):
            raise PawRadialParseError(
                f"Dataset {self.dataset_index}: expected {label} selector {first_char!r}, got {line!r}."
            )
        return line

    def read_float_values(self, count: int, label: str) -> np.ndarray:
        values: list[float] = []
        while self.index < len(self.lines) and len(values) < count:
            line = self.lines[self.index]
            self.index += 1
            tokens = _FLOAT_RE.findall(line)
            if not tokens:
                if values:
                    raise PawRadialParseError(
                        f"Dataset {self.dataset_index}: hit nonnumeric line while reading {label}; "
                        f"got {len(values)}/{count} values."
                    )
                continue
            values.extend(_fortran_float(token) for token in tokens)
        if len(values) != count:
            raise PawRadialParseError(
                f"Dataset {self.dataset_index}: expected {count} values for {label}, got {len(values)}."
            )
        return np.asarray(values, dtype=float)


def _projector_l_from_groups(groups: object) -> np.ndarray:
    values: list[int] = []
    for group in groups:
        values.extend([int(group.l)] * int(group.projector_count))
    return np.asarray(values, dtype=int)


def _parse_radial_dataset(index: int, text: str, channel_count: int, projector_l: np.ndarray, species: str) -> PawRadialDataset:
    cursor = _LineCursor(text.splitlines(), dataset_index=index)
    cursor.find_exact("PAW radial sets")
    header = cursor.next_nonempty_line().split()
    if len(header) < 2:
        raise PawRadialParseError(f"Dataset {index}: bad PAW radial sets header {header!r}.")
    nmax = int(float(header[0]))
    psdmax = _fortran_float(header[1])
    if nmax <= 0 or channel_count <= 0:
        raise PawRadialParseError(f"Dataset {index}: invalid nmax={nmax}, channel_count={channel_count}.")

    cursor.next_nonempty_line()  # Fortran format line, e.g. (5E20.12)
    cursor.expect_label("a", "augmentation charges")
    qpaw_l0 = cursor.read_float_values(channel_count * channel_count, "QPAW(:,:,0)").reshape(
        (channel_count, channel_count), order="F"
    )
    cursor.expect_label("u", "onsite atomic overlap QATO")
    qato = cursor.read_float_values(channel_count * channel_count, "QATO").reshape(
        (channel_count, channel_count), order="F"
    )
    cursor.expect_label("g", "radial grid")
    radial_grid = cursor.read_float_values(nmax, "radial grid")

    cursor.expect_label("a", "all-electron potential")
    cursor.read_float_values(nmax, "all-electron potential")
    cursor.expect_label("c", "all-electron core charge density")
    cursor.read_float_values(nmax, "all-electron core charge density")

    label = cursor.next_nonempty_line()
    if label.lower().startswith("k"):
        cursor.read_float_values(nmax, "all-electron kinetic energy density")
        label = cursor.next_nonempty_line()
    if label.lower().startswith("m"):
        cursor.read_float_values(nmax, "pseudo kinetic energy density")
        label = cursor.next_nonempty_line()
    if label.lower().startswith("l"):
        cursor.read_float_values(nmax, "local pseudopotential core")
        label = cursor.next_nonempty_line()
    if not label.lower().startswith("p"):
        raise PawRadialParseError(f"Dataset {index}: expected pseudo potential selector, got {label!r}.")
    cursor.read_float_values(nmax, "pseudo potential")
    cursor.expect_label("c", "pseudo core charge density")
    cursor.read_float_values(nmax, "pseudo core charge density")

    wps = np.zeros((nmax, channel_count), dtype=float)
    wae = np.zeros((nmax, channel_count), dtype=float)
    for channel in range(channel_count):
        cursor.expect_label("p", f"pseudo wavefunction channel {channel}")
        wps[:, channel] = cursor.read_float_values(nmax, f"pseudo wavefunction channel {channel}")
        cursor.expect_label("a", f"all-electron wavefunction channel {channel}")
        wae[:, channel] = cursor.read_float_values(nmax, f"all-electron wavefunction channel {channel}")

    return PawRadialDataset(
        index=int(index),
        species=species,
        nmax=int(nmax),
        psdmax=float(psdmax),
        projector_l=np.asarray(projector_l, dtype=int),
        qpaw_l0=np.asarray(qpaw_l0, dtype=float),
        qato=qato,
        radial_grid=np.asarray(radial_grid, dtype=float),
        wps=wps,
        wae=wae,
    )


def read_paw_radial_data(path: str | Path) -> PawRadialData:
    path = Path(path)
    text = path.read_text(errors="replace")
    chunks = _split_potcar_datasets(text)
    metadata = read_potcar(path)
    if len(chunks) != len(metadata.datasets):
        raise PawRadialParseError(
            f"POTCAR split mismatch for {path}: chunks={len(chunks)}, metadata datasets={len(metadata.datasets)}."
        )
    datasets: list[PawRadialDataset] = []
    for dataset, chunk in zip(metadata.datasets, chunks):
        projector_l = _projector_l_from_groups(dataset.nonlocal_projector_groups)
        if projector_l.size == 0:
            projector_l = np.asarray([channel.l for channel in dataset.projector_channels], dtype=int)
        datasets.append(
            _parse_radial_dataset(
                int(dataset.index),
                chunk,
                int(projector_l.size),
                projector_l,
                dataset.species,
            )
        )
    return PawRadialData(path=path, datasets=tuple(datasets))
