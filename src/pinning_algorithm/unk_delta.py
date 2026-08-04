from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import mmap
import os
import re
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np


_INT32 = np.dtype("<i4")
_FLOAT64 = np.dtype("<f8")
_COMPLEX128 = np.dtype("<c16")
_PROFILE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


class FortranRecordError(ValueError):
    """Raised when a sequential-unformatted Fortran record is malformed."""


class FortranRecordReader:
    """Read little-endian Fortran sequential-unformatted records."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._handle = self.path.open("rb")

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "FortranRecordReader":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def read_record(self, label: str) -> bytes:
        marker = self._handle.read(4)
        if len(marker) != 4:
            raise FortranRecordError(f"{self.path}: missing leading marker for {label}")
        length = struct.unpack("<i", marker)[0]
        if length < 0:
            raise FortranRecordError(
                f"{self.path}: split records are not supported for {label} (marker={length})"
            )
        payload = self._handle.read(length)
        if len(payload) != length:
            raise FortranRecordError(
                f"{self.path}: truncated {label}: got {len(payload)} of {length} bytes"
            )
        trailer = self._handle.read(4)
        if len(trailer) != 4 or struct.unpack("<i", trailer)[0] != length:
            raise FortranRecordError(f"{self.path}: inconsistent trailing marker for {label}")
        return payload


def _scalar(payload: bytes, dtype: np.dtype, label: str) -> Any:
    values = np.frombuffer(payload, dtype=dtype)
    if values.size != 1:
        raise FortranRecordError(f"{label}: expected one value, found {values.size}")
    return values[0]


def _array(
    payload: bytes,
    dtype: np.dtype,
    shape: Sequence[int],
    label: str,
) -> np.ndarray:
    expected = int(np.prod(np.asarray(shape, dtype=np.int64)))
    values = np.frombuffer(payload, dtype=dtype)
    if values.size != expected:
        raise FortranRecordError(f"{label}: expected {expected} values, found {values.size}")
    return np.array(values.reshape(tuple(shape), order="F"), copy=True, order="F")


@dataclass
class WannierCheckpoint:
    path: Path
    header: str
    num_bands: int
    excluded_bands: np.ndarray
    real_lattice_angstrom: np.ndarray
    reciprocal_lattice: np.ndarray
    num_kpoints: int
    mp_grid: np.ndarray
    kpoints_lattice: np.ndarray
    num_neighbors: int
    num_wannier: int
    checkpoint_stage: str
    have_disentangled: bool
    lwindow: np.ndarray
    ndimwin: np.ndarray
    u_matrix_opt: Optional[np.ndarray]
    u_matrix: np.ndarray

    def combined_coefficients(
        self,
        kpoint: int,
        wannier_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        selected = np.asarray(wannier_indices, dtype=np.int64)
        if np.any(selected < 0) or np.any(selected >= self.num_wannier):
            raise IndexError("Wannier index is outside the checkpoint range")
        if self.have_disentangled:
            if self.u_matrix_opt is None:
                raise ValueError("Disentangled checkpoint has no Uopt matrix")
            included = np.flatnonzero(self.lwindow[:, kpoint]).astype(np.int64)
            ndim = int(self.ndimwin[kpoint])
            if included.size != ndim:
                raise ValueError(
                    f"k-point {kpoint + 1}: lwindow has {included.size} bands, ndimwin={ndim}"
                )
            coefficients = (
                self.u_matrix_opt[:ndim, :, kpoint]
                @ self.u_matrix[:, selected, kpoint]
            )
            return included, np.asarray(coefficients, dtype=np.complex128)

        if self.num_bands != self.num_wannier:
            raise ValueError(
                "A non-disentangled checkpoint must have num_bands == num_wannier "
                "to reproduce Wannier90 plot_wannier"
            )
        included = np.arange(self.num_wannier, dtype=np.int64)
        return included, np.asarray(
            self.u_matrix[:, selected, kpoint], dtype=np.complex128
        )


def read_wannier_checkpoint(path: Path) -> WannierCheckpoint:
    """Read only the checkpoint records needed for UNK-to-Wannier contraction."""

    checkpoint_path = Path(path).resolve()
    with FortranRecordReader(checkpoint_path) as records:
        header = records.read_record("header").decode("ascii", errors="replace").rstrip()
        num_bands = int(_scalar(records.read_record("num_bands"), _INT32, "num_bands"))
        num_excluded = int(
            _scalar(records.read_record("num_exclude_bands"), _INT32, "num_exclude_bands")
        )
        if num_bands <= 0 or num_excluded < 0:
            raise FortranRecordError("Invalid band counts in checkpoint")
        excluded_bands = _array(
            records.read_record("exclude_bands"),
            _INT32,
            (num_excluded,),
            "exclude_bands",
        )
        real_lattice = _array(
            records.read_record("real_lattice"), _FLOAT64, (3, 3), "real_lattice"
        )
        reciprocal_lattice = _array(
            records.read_record("reciprocal_lattice"),
            _FLOAT64,
            (3, 3),
            "reciprocal_lattice",
        )
        num_kpoints = int(
            _scalar(records.read_record("num_kpoints"), _INT32, "num_kpoints")
        )
        mp_grid = _array(records.read_record("mp_grid"), _INT32, (3,), "mp_grid")
        kpoints = _array(
            records.read_record("kpoints_lattice"),
            _FLOAT64,
            (3, num_kpoints),
            "kpoints_lattice",
        )
        num_neighbors = int(
            _scalar(records.read_record("nntot"), _INT32, "nntot")
        )
        num_wannier = int(
            _scalar(records.read_record("num_wannier"), _INT32, "num_wannier")
        )
        checkpoint_stage = records.read_record("checkpoint_stage").decode(
            "ascii", errors="replace"
        ).strip()
        have_disentangled = bool(
            int(_scalar(records.read_record("have_disentangled"), _INT32, "have_disentangled"))
        )

        if have_disentangled:
            records.read_record("omega_invariant")
            lwindow_i4 = _array(
                records.read_record("lwindow"),
                _INT32,
                (num_bands, num_kpoints),
                "lwindow",
            )
            lwindow = lwindow_i4 != 0
            ndimwin = _array(
                records.read_record("ndimwin"),
                _INT32,
                (num_kpoints,),
                "ndimwin",
            )
            u_matrix_opt = _array(
                records.read_record("u_matrix_opt"),
                _COMPLEX128,
                (num_bands, num_wannier, num_kpoints),
                "u_matrix_opt",
            )
        else:
            lwindow = np.ones((num_bands, num_kpoints), dtype=bool, order="F")
            ndimwin = np.full(num_kpoints, num_wannier, dtype=np.int32)
            u_matrix_opt = None

        u_matrix = _array(
            records.read_record("u_matrix"),
            _COMPLEX128,
            (num_wannier, num_wannier, num_kpoints),
            "u_matrix",
        )

    return WannierCheckpoint(
        path=checkpoint_path,
        header=header,
        num_bands=num_bands,
        excluded_bands=excluded_bands,
        real_lattice_angstrom=real_lattice,
        reciprocal_lattice=reciprocal_lattice,
        num_kpoints=num_kpoints,
        mp_grid=mp_grid,
        kpoints_lattice=kpoints,
        num_neighbors=num_neighbors,
        num_wannier=num_wannier,
        checkpoint_stage=checkpoint_stage,
        have_disentangled=have_disentangled,
        lwindow=lwindow,
        ndimwin=ndimwin,
        u_matrix_opt=u_matrix_opt,
        u_matrix=u_matrix,
    )


@dataclass(frozen=True)
class UnkHeader:
    dimensions: tuple[int, int, int]
    kpoint_index: int
    num_bands: int

    @property
    def num_grid_points(self) -> int:
        return int(np.prod(np.asarray(self.dimensions, dtype=np.int64)))


class UnkReader:
    """Read band-major complex grid blocks from one scalar Wannier90 UNK file."""

    def __init__(self, path: Path, io_backend: str = "mmap") -> None:
        self.path = Path(path).resolve()
        self.io_backend = io_backend
        if io_backend not in {"mmap", "pread"}:
            raise ValueError(f"Unsupported UNK I/O backend: {io_backend}")
        self._fd = os.open(str(self.path), os.O_RDONLY)
        self._mapping: Optional[mmap.mmap] = None
        self._view: Optional[np.ndarray] = None
        self.bytes_read = 0

        raw_header = os.pread(self._fd, 28, 0)
        if len(raw_header) != 28:
            self.close()
            raise FortranRecordError(f"{self.path}: truncated UNK header")
        leading = struct.unpack("<i", raw_header[:4])[0]
        trailing = struct.unpack("<i", raw_header[24:28])[0]
        if leading != 20 or trailing != 20:
            self.close()
            raise FortranRecordError(f"{self.path}: invalid UNK header record markers")
        nx, ny, nz, ik, nbnd = struct.unpack("<5i", raw_header[4:24])
        self.header = UnkHeader((nx, ny, nz), ik, nbnd)
        if min(nx, ny, nz, ik, nbnd) <= 0:
            self.close()
            raise FortranRecordError(f"{self.path}: invalid UNK header values")

        self._band_payload_bytes = self.header.num_grid_points * _COMPLEX128.itemsize
        self._band_record_bytes = self._band_payload_bytes + 8
        expected_size = 28 + self.header.num_bands * self._band_record_bytes
        actual_size = self.path.stat().st_size
        if actual_size != expected_size:
            self.close()
            raise FortranRecordError(
                f"{self.path}: size {actual_size} differs from expected {expected_size}"
            )

        if io_backend == "mmap":
            self._mapping = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
            self._view = np.ndarray(
                (self.header.num_bands, self.header.num_grid_points),
                dtype=_COMPLEX128,
                buffer=self._mapping,
                offset=32,
                strides=(self._band_record_bytes, _COMPLEX128.itemsize),
            )

    def close(self) -> None:
        self._view = None
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None
        if getattr(self, "_fd", -1) >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "UnkReader":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _data_offset(self, band: int, grid_start: int = 0) -> int:
        return 32 + band * self._band_record_bytes + grid_start * _COMPLEX128.itemsize

    def read_block(
        self,
        band_indices: np.ndarray,
        grid_start: int,
        grid_stop: int,
    ) -> np.ndarray:
        bands = np.asarray(band_indices, dtype=np.int64)
        if bands.ndim != 1 or bands.size == 0:
            raise ValueError("band_indices must be a non-empty one-dimensional array")
        if np.any(bands < 0) or np.any(bands >= self.header.num_bands):
            raise IndexError("UNK band index is outside the file")
        if not 0 <= grid_start < grid_stop <= self.header.num_grid_points:
            raise IndexError("Invalid UNK grid block")
        num_points = grid_stop - grid_start

        if self.io_backend == "mmap":
            if self._view is None:
                raise RuntimeError("UNK mmap is closed")
            consecutive = bool(
                bands.size == 1 or np.all(np.diff(bands) == 1)
            )
            if consecutive:
                rows = self._view[int(bands[0]) : int(bands[-1]) + 1, grid_start:grid_stop]
            else:
                rows = self._view[bands, grid_start:grid_stop]
            packed = np.ascontiguousarray(rows, dtype=np.complex128)
        else:
            packed = np.empty((bands.size, num_points), dtype=np.complex128)
            byte_count = num_points * _COMPLEX128.itemsize
            for row, band in enumerate(bands):
                payload = os.pread(
                    self._fd,
                    byte_count,
                    self._data_offset(int(band), grid_start),
                )
                if len(payload) != byte_count:
                    raise FortranRecordError(
                        f"{self.path}: truncated band {band + 1}, grid {grid_start}:{grid_stop}"
                    )
                packed[row, :] = np.frombuffer(payload, dtype=_COMPLEX128)

        self.bytes_read += int(bands.size * num_points * _COMPLEX128.itemsize)
        return packed.T

    def read_points(self, band_indices: np.ndarray, grid_indices: np.ndarray) -> np.ndarray:
        points = np.asarray(grid_indices, dtype=np.int64)
        if points.ndim != 1 or points.size == 0:
            raise ValueError("grid_indices must be a non-empty one-dimensional array")
        if np.any(points < 0) or np.any(points >= self.header.num_grid_points):
            raise IndexError("UNK grid index is outside the file")

        order = np.argsort(points, kind="stable")
        sorted_points = points[order]
        sorted_values = np.empty(
            (points.size, len(band_indices)), dtype=np.complex128
        )
        run_start = 0
        while run_start < sorted_points.size:
            run_stop = run_start + 1
            while (
                run_stop < sorted_points.size
                and sorted_points[run_stop] == sorted_points[run_stop - 1] + 1
            ):
                run_stop += 1
            first = int(sorted_points[run_start])
            last = int(sorted_points[run_stop - 1]) + 1
            sorted_values[run_start:run_stop, :] = self.read_block(
                band_indices, first, last
            )
            run_start = run_stop
        values = np.empty_like(sorted_values)
        values[order, :] = sorted_values
        return values


@dataclass(frozen=True)
class PairingProfile:
    name: str
    mode: str
    delta0_ev: float
    impurity_center_xy_angstrom: tuple[float, float]
    impurity_strength: float = 0.0
    impurity_length_angstrom: float = 1.0
    vortex_center_xy_angstrom: Optional[tuple[float, float]] = None
    coherence_length_angstrom: Optional[float] = None

    def evaluate(self, coordinates_angstrom: np.ndarray) -> np.ndarray:
        xy = np.asarray(coordinates_angstrom[:, :2], dtype=np.float64)
        impurity_center = np.asarray(self.impurity_center_xy_angstrom, dtype=np.float64)
        impurity_radius = np.linalg.norm(xy - impurity_center[None, :], axis=1)
        if self.impurity_strength == 0.0:
            suppression = np.ones(xy.shape[0], dtype=np.float64)
        else:
            suppression = 1.0 - self.impurity_strength * np.exp(
                -((impurity_radius / self.impurity_length_angstrom) ** 2)
            )
            suppression = np.clip(suppression, 0.0, None)

        if self.mode == "no_vortex":
            return np.asarray(self.delta0_ev * suppression, dtype=np.complex128)
        if self.mode != "vortex":
            raise ValueError(f"Unsupported profile mode: {self.mode}")
        if self.vortex_center_xy_angstrom is None or self.coherence_length_angstrom is None:
            raise ValueError(
                f"Profile {self.name}: vortex center and coherence length are required"
            )
        center = np.asarray(self.vortex_center_xy_angstrom, dtype=np.float64)
        relative = xy - center[None, :]
        radius = np.linalg.norm(relative, axis=1)
        angle = np.arctan2(relative[:, 1], relative[:, 0])
        amplitude = self.delta0_ev * np.tanh(radius / self.coherence_length_angstrom)
        return np.asarray(amplitude * suppression, dtype=np.complex128) * np.exp(
            1.0j * angle
        )


def _pair(value: Any, label: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must contain exactly two numbers")
    return float(value[0]), float(value[1])


def load_profiles(path: Path) -> tuple[list[PairingProfile], str]:
    profile_path = Path(path).resolve()
    payload = json.loads(profile_path.read_text())
    entries = payload.get("profiles") if isinstance(payload, dict) else payload
    if not isinstance(entries, list) or not entries:
        raise ValueError("Profile JSON must contain a non-empty 'profiles' list")

    profiles: list[PairingProfile] = []
    names: set[str] = set()
    for raw in entries:
        if not isinstance(raw, dict):
            raise ValueError("Every profile entry must be an object")
        name = str(raw["name"])
        if not _PROFILE_NAME.fullmatch(name) or name in names:
            raise ValueError(f"Invalid or duplicate profile name: {name!r}")
        names.add(name)
        mode = str(raw["mode"])
        if mode not in {"no_vortex", "vortex"}:
            raise ValueError(f"Profile {name}: mode must be no_vortex or vortex")
        impurity_length = float(raw.get("impurity_length_angstrom", 1.0))
        coherence_length_raw = raw.get("coherence_length_angstrom")
        profile = PairingProfile(
            name=name,
            mode=mode,
            delta0_ev=float(raw["delta0_ev"]),
            impurity_center_xy_angstrom=_pair(
                raw.get("impurity_center_xy_angstrom", (0.0, 0.0)),
                f"{name}.impurity_center_xy_angstrom",
            ),
            impurity_strength=float(raw.get("impurity_strength", 0.0)),
            impurity_length_angstrom=impurity_length,
            vortex_center_xy_angstrom=(
                _pair(raw["vortex_center_xy_angstrom"], f"{name}.vortex_center_xy_angstrom")
                if mode == "vortex"
                else None
            ),
            coherence_length_angstrom=(
                float(coherence_length_raw) if coherence_length_raw is not None else None
            ),
        )
        if profile.delta0_ev < 0.0:
            raise ValueError(f"Profile {name}: delta0_ev must be non-negative")
        if not 0.0 <= profile.impurity_strength <= 1.0:
            raise ValueError(f"Profile {name}: impurity_strength must be in [0, 1]")
        if profile.impurity_length_angstrom <= 0.0:
            raise ValueError(f"Profile {name}: impurity length must be positive")
        if mode == "vortex" and (
            profile.coherence_length_angstrom is None
            or profile.coherence_length_angstrom <= 0.0
        ):
            raise ValueError(f"Profile {name}: coherence length must be positive")
        profiles.append(profile)

    canonical = json.dumps(
        [asdict(profile) for profile in profiles], sort_keys=True, separators=(",", ":")
    )
    return profiles, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_wannier_indices(specification: Optional[str], num_wannier: int) -> np.ndarray:
    if specification is None or not specification.strip():
        return np.arange(num_wannier, dtype=np.int64)
    indices: list[int] = []
    for token in specification.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_text, stop_text = token.split("-", 1)
            start, stop = int(start_text), int(stop_text)
            if stop < start:
                raise ValueError(f"Descending Wannier range is not allowed: {token}")
            indices.extend(range(start - 1, stop))
        else:
            indices.append(int(token) - 1)
    selected = np.asarray(indices, dtype=np.int64)
    if selected.size == 0 or len(np.unique(selected)) != selected.size:
        raise ValueError("Wannier selection must be non-empty and contain no duplicates")
    if np.any(selected < 0) or np.any(selected >= num_wannier):
        raise ValueError(f"Wannier selection is outside 1..{num_wannier}")
    return selected


def parse_kpoint_indices(specification: Optional[str], num_kpoints: int) -> np.ndarray:
    if specification is None or not specification.strip():
        return np.arange(num_kpoints, dtype=np.int64)
    selected = parse_wannier_indices(specification, num_kpoints)
    return selected


def raw_grid_fractional_coordinates(
    raw_indices: np.ndarray,
    dimensions: tuple[int, int, int],
) -> np.ndarray:
    """Return Wannier90 plot coordinates for raw UNK linear grid indices."""

    indices = np.asarray(raw_indices, dtype=np.int64)
    nx, ny, nz = dimensions
    ix = indices % nx
    iy = (indices // nx) % ny
    iz = indices // (nx * ny)
    fractions = np.empty((indices.size, 3), dtype=np.float64)
    for column, values, count in ((0, ix, nx), (1, iy, ny), (2, iz, nz)):
        fractions[:, column] = values / float(count)
        fractions[values == count - 1, column] = -1.0 / float(count)
    return fractions


def output_to_raw_grid_indices(
    output_indices: np.ndarray,
    dimensions: tuple[int, int, int],
) -> np.ndarray:
    indices = np.asarray(output_indices, dtype=np.int64)
    nx, ny, nz = dimensions
    total = nx * ny * nz
    if np.any(indices < 0) or np.any(indices >= total):
        raise IndexError("Output grid index is outside the grid")
    ox = indices % nx
    oy = (indices // nx) % ny
    oz = indices // (nx * ny)
    rx = (ox - 1) % nx
    ry = (oy - 1) % ny
    rz = (oz - 1) % nz
    return rx + nx * (ry + ny * rz)


def raw_to_output_grid_indices(
    raw_indices: np.ndarray,
    dimensions: tuple[int, int, int],
) -> np.ndarray:
    indices = np.asarray(raw_indices, dtype=np.int64)
    nx, ny, nz = dimensions
    total = nx * ny * nz
    if np.any(indices < 0) or np.any(indices >= total):
        raise IndexError("Raw grid index is outside the grid")
    rx = indices % nx
    ry = (indices // nx) % ny
    rz = indices // (nx * ny)
    ox = (rx + 1) % nx
    oy = (ry + 1) % ny
    oz = (rz + 1) % nz
    return ox + nx * (oy + ny * oz)


def _open_unk_readers(
    unk_directory: Path,
    checkpoint: WannierCheckpoint,
    io_backend: str,
) -> list[UnkReader]:
    readers: list[UnkReader] = []
    try:
        for kpoint in range(checkpoint.num_kpoints):
            reader = UnkReader(
                Path(unk_directory) / f"UNK{kpoint + 1:05d}.1",
                io_backend=io_backend,
            )
            if reader.header.kpoint_index != kpoint + 1:
                raise ValueError(
                    f"{reader.path}: header k-point {reader.header.kpoint_index}, "
                    f"expected {kpoint + 1}"
                )
            if reader.header.num_bands < checkpoint.num_bands:
                raise ValueError(
                    f"{reader.path}: {reader.header.num_bands} bands, checkpoint needs "
                    f"{checkpoint.num_bands}"
                )
            if readers and reader.header.dimensions != readers[0].header.dimensions:
                raise ValueError("UNK files do not share one FFT grid")
            readers.append(reader)
    except BaseException:
        for reader in readers:
            reader.close()
        raise
    return readers


def reconstruct_points(
    checkpoint_path: Path,
    unk_directory: Path,
    output_grid_indices: np.ndarray,
    wannier_indices: np.ndarray,
    io_backend: str = "pread",
) -> tuple[np.ndarray, UnkHeader]:
    """Reconstruct selected Wannier functions at selected XSF-order grid points."""

    checkpoint = read_wannier_checkpoint(checkpoint_path)
    selected = np.asarray(wannier_indices, dtype=np.int64)
    coefficients = [
        checkpoint.combined_coefficients(kpoint, selected)
        for kpoint in range(checkpoint.num_kpoints)
    ]
    readers = _open_unk_readers(unk_directory, checkpoint, io_backend)
    try:
        header = readers[0].header
        output_indices = np.asarray(output_grid_indices, dtype=np.int64)
        raw_indices = output_to_raw_grid_indices(output_indices, header.dimensions)
        fractions = raw_grid_fractional_coordinates(raw_indices, header.dimensions)
        values = np.zeros((raw_indices.size, selected.size), dtype=np.complex128)
        for kpoint, reader in enumerate(readers):
            included, combined = coefficients[kpoint]
            periodic = reader.read_points(included, raw_indices)
            phase = np.exp(
                2.0j
                * np.pi
                * (fractions @ checkpoint.kpoints_lattice[:, kpoint])
            )
            values += (periodic @ combined) * phase[:, None]
        values /= float(checkpoint.num_kpoints)
        return values, header
    finally:
        for reader in readers:
            reader.close()


def _balanced_slice(start: int, stop: int, rank: int, world_size: int) -> tuple[int, int]:
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError("Invalid rank/world_size")
    length = stop - start
    return (
        start + (length * rank) // world_size,
        start + (length * (rank + 1)) // world_size,
    )


def _input_fingerprint(path: Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _partial_path(directory: Path, rank: int, world_size: int) -> Path:
    return Path(directory) / f"partial_rank_{rank:05d}_of_{world_size:05d}.npz"


def _write_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    temporary.replace(path)


def compute_shard(
    *,
    checkpoint_path: Path,
    unk_directory: Path,
    profiles: Sequence[PairingProfile],
    profile_hash: str,
    partial_directory: Path,
    rank: int,
    world_size: int,
    chunk_points: int,
    io_backend: str,
    wannier_indices: Optional[np.ndarray] = None,
    grid_start: int = 0,
    grid_stop: Optional[int] = None,
    progress_every: int = 1,
) -> Path:
    if chunk_points <= 0:
        raise ValueError("chunk_points must be positive")
    checkpoint = read_wannier_checkpoint(checkpoint_path)
    selected = (
        np.arange(checkpoint.num_wannier, dtype=np.int64)
        if wannier_indices is None
        else np.asarray(wannier_indices, dtype=np.int64)
    )
    if selected.size == 0:
        raise ValueError("At least one Wannier function must be selected")
    coefficients = [
        checkpoint.combined_coefficients(kpoint, selected)
        for kpoint in range(checkpoint.num_kpoints)
    ]
    readers = _open_unk_readers(unk_directory, checkpoint, io_backend)
    started = time.perf_counter()
    try:
        header = readers[0].header
        total_grid = header.num_grid_points
        domain_stop = total_grid if grid_stop is None else int(grid_stop)
        if not 0 <= grid_start < domain_stop <= total_grid:
            raise ValueError("Invalid global grid domain")
        shard_start, shard_stop = _balanced_slice(
            int(grid_start), domain_stop, rank, world_size
        )
        if shard_start == shard_stop:
            raise ValueError("This rank owns no grid points")

        n_wannier = selected.size
        overlap = np.zeros((n_wannier, n_wannier), dtype=np.complex128)
        anomalous_overlap = np.zeros_like(overlap)
        delta_matrices = np.zeros(
            (len(profiles), n_wannier, n_wannier), dtype=np.complex128
        )
        max_abs2 = np.full(n_wannier, -np.inf, dtype=np.float64)
        max_value = np.zeros(n_wannier, dtype=np.complex128)
        max_grid_index = np.full(n_wannier, np.iinfo(np.int64).max, dtype=np.int64)
        dvol = abs(float(np.linalg.det(checkpoint.real_lattice_angstrom))) / float(
            total_grid
        )
        timing = {
            "unk_read_and_wannier_gemm_s": 0.0,
            "matrix_accumulation_s": 0.0,
        }

        chunks = list(range(shard_start, shard_stop, chunk_points))
        for chunk_number, start in enumerate(chunks, start=1):
            stop = min(shard_stop, start + chunk_points)
            raw_indices = np.arange(start, stop, dtype=np.int64)
            fractions = raw_grid_fractional_coordinates(
                raw_indices, header.dimensions
            )
            coordinates = fractions @ checkpoint.real_lattice_angstrom
            wannier = np.zeros((stop - start, n_wannier), dtype=np.complex128)

            contraction_started = time.perf_counter()
            for kpoint, reader in enumerate(readers):
                included, combined = coefficients[kpoint]
                periodic = reader.read_block(included, start, stop)
                phase = np.exp(
                    2.0j
                    * np.pi
                    * (fractions @ checkpoint.kpoints_lattice[:, kpoint])
                )
                wannier += (periodic @ combined) * phase[:, None]
            wannier /= float(checkpoint.num_kpoints)
            timing["unk_read_and_wannier_gemm_s"] += (
                time.perf_counter() - contraction_started
            )

            accumulation_started = time.perf_counter()
            absolute_squared = wannier.real**2 + wannier.imag**2
            local_positions = np.argmax(absolute_squared, axis=0)
            local_abs2 = absolute_squared[local_positions, np.arange(n_wannier)]
            local_indices = raw_indices[local_positions]
            replace = (local_abs2 > max_abs2) | (
                (local_abs2 == max_abs2) & (local_indices < max_grid_index)
            )
            max_abs2[replace] = local_abs2[replace]
            max_value[replace] = wannier[local_positions[replace], np.flatnonzero(replace)]
            max_grid_index[replace] = local_indices[replace]

            overlap += dvol * (wannier.conjugate().T @ wannier)
            anomalous_overlap += dvol * (wannier.T @ wannier)
            wannier_conjugate = wannier.conjugate()
            left_pairing = wannier_conjugate.T
            for profile_index, profile in enumerate(profiles):
                delta_values = profile.evaluate(coordinates)
                delta_matrices[profile_index] += dvol * (
                    left_pairing
                    @ (delta_values[:, None] * wannier_conjugate)
                )
            timing["matrix_accumulation_s"] += (
                time.perf_counter() - accumulation_started
            )
            if (
                progress_every > 0
                and (chunk_number % progress_every == 0 or chunk_number == len(chunks))
            ):
                print(
                    f"[rank {rank}/{world_size}] chunk {chunk_number}/{len(chunks)} "
                    f"grid {start}:{stop}",
                    flush=True,
                )

        bytes_read = int(sum(reader.bytes_read for reader in readers))
        metadata = {
            "kind": "unk_to_delta_partial_v1",
            "compute_mode": "grid-sharded",
            "rank": int(rank),
            "world_size": int(world_size),
            "checkpoint": _input_fingerprint(checkpoint.path),
            "unk_directory": str(Path(unk_directory).resolve()),
            "unk_files": [_input_fingerprint(reader.path) for reader in readers],
            "dimensions": list(header.dimensions),
            "num_grid_points": int(total_grid),
            "grid_domain_start": int(grid_start),
            "grid_domain_stop": int(domain_stop),
            "shard_start": int(shard_start),
            "shard_stop": int(shard_stop),
            "num_bands": int(checkpoint.num_bands),
            "num_kpoints": int(checkpoint.num_kpoints),
            "mp_grid": [int(value) for value in checkpoint.mp_grid],
            "kpoint_indices_1based": list(range(1, checkpoint.num_kpoints + 1)),
            "kpoint_complete": True,
            "num_wannier_checkpoint": int(checkpoint.num_wannier),
            "wannier_indices_1based": [int(value + 1) for value in selected],
            "profiles": [asdict(profile) for profile in profiles],
            "profile_hash": profile_hash,
            "io_backend": io_backend,
            "chunk_points": int(chunk_points),
            "dvol_angstrom3": float(dvol),
            "bytes_read": bytes_read,
            "timing": {
                **timing,
                "total_s": float(time.perf_counter() - started),
            },
            "thread_environment": {
                name: os.environ.get(name, "")
                for name in (
                    "SLURM_CPUS_PER_TASK",
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                )
            },
        }
        output = _partial_path(partial_directory, rank, world_size)
        _write_npz_atomic(
            output,
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
            overlap_raw=overlap,
            anomalous_overlap_raw=anomalous_overlap,
            delta_raw=delta_matrices,
            max_abs2=max_abs2,
            max_value=max_value,
            max_grid_index=max_grid_index,
        )
        print(json.dumps({"partial": str(output.resolve()), **metadata["timing"]}), flush=True)
        return output
    finally:
        for reader in readers:
            reader.close()


def compute_buffered(
    *,
    checkpoint_path: Path,
    unk_directory: Path,
    profiles: Sequence[PairingProfile],
    profile_hash: str,
    partial_directory: Path,
    chunk_points: int,
    io_backend: str,
    wannier_indices: Optional[np.ndarray] = None,
    kpoint_indices: Optional[np.ndarray] = None,
    matrix_workers: int = 1,
    progress_every: int = 1,
) -> Path:
    """Contract band-major UNK data sequentially while retaining W(r,i) in RAM."""

    if chunk_points <= 0:
        raise ValueError("chunk_points must be positive")
    if matrix_workers <= 0:
        raise ValueError("matrix_workers must be positive")
    if int(os.environ.get("SLURM_NTASKS", "1")) != 1:
        raise ValueError("compute-buffered requires one process; use threaded BLAS within it")
    started = time.perf_counter()
    checkpoint = read_wannier_checkpoint(checkpoint_path)
    selected_wannier = (
        np.arange(checkpoint.num_wannier, dtype=np.int64)
        if wannier_indices is None
        else np.asarray(wannier_indices, dtype=np.int64)
    )
    selected_kpoints = (
        np.arange(checkpoint.num_kpoints, dtype=np.int64)
        if kpoint_indices is None
        else np.asarray(kpoint_indices, dtype=np.int64)
    )
    if selected_wannier.size == 0 or selected_kpoints.size == 0:
        raise ValueError("Wannier and k-point selections must be non-empty")
    if np.any(selected_kpoints < 0) or np.any(selected_kpoints >= checkpoint.num_kpoints):
        raise ValueError("K-point selection is outside the checkpoint range")

    first_path = Path(unk_directory) / f"UNK{int(selected_kpoints[0]) + 1:05d}.1"
    with UnkReader(first_path, io_backend="pread") as first_reader:
        header = first_reader.header
    total_grid = header.num_grid_points
    dimensions = header.dimensions
    raw_indices = np.arange(total_grid, dtype=np.int64)
    fractions = raw_grid_fractional_coordinates(raw_indices, dimensions)
    del raw_indices

    n_wannier = selected_wannier.size
    wannier = np.zeros((total_grid, n_wannier), dtype=np.complex128)
    timing = {
        "sequential_unk_pack_s": 0.0,
        "wannier_gemm_and_phase_s": 0.0,
        "matrix_accumulation_s": 0.0,
    }
    bytes_read = 0
    unk_paths: list[Path] = []
    max_included_bands = 0

    for sequence, kpoint_value in enumerate(selected_kpoints, start=1):
        kpoint = int(kpoint_value)
        included, combined = checkpoint.combined_coefficients(kpoint, selected_wannier)
        max_included_bands = max(max_included_bands, int(included.size))
        unk_path = Path(unk_directory) / f"UNK{kpoint + 1:05d}.1"
        unk_paths.append(unk_path.resolve())
        with UnkReader(unk_path, io_backend=io_backend) as reader:
            if reader.header.dimensions != dimensions:
                raise ValueError(f"{reader.path}: inconsistent FFT grid")
            if reader.header.kpoint_index != kpoint + 1:
                raise ValueError(f"{reader.path}: inconsistent k-point index")
            if reader.header.num_bands < checkpoint.num_bands:
                raise ValueError(f"{reader.path}: insufficient band count")
            read_started = time.perf_counter()
            periodic = reader.read_block(included, 0, total_grid)
            timing["sequential_unk_pack_s"] += time.perf_counter() - read_started
            bytes_read += int(reader.bytes_read)

        gemm_started = time.perf_counter()
        contribution = periodic @ combined
        del periodic
        phase = np.exp(
            2.0j * np.pi * (fractions @ checkpoint.kpoints_lattice[:, kpoint])
        )
        contribution *= phase[:, None]
        del phase
        wannier += contribution / float(checkpoint.num_kpoints)
        del contribution
        timing["wannier_gemm_and_phase_s"] += time.perf_counter() - gemm_started
        print(
            f"[buffered] k-point {sequence}/{selected_kpoints.size} "
            f"(checkpoint index {kpoint + 1})",
            flush=True,
        )

    del fractions
    overlap = np.zeros((n_wannier, n_wannier), dtype=np.complex128)
    anomalous_overlap = np.zeros_like(overlap)
    delta_matrices = np.zeros(
        (len(profiles), n_wannier, n_wannier), dtype=np.complex128
    )
    max_abs2 = np.full(n_wannier, -np.inf, dtype=np.float64)
    max_value = np.zeros(n_wannier, dtype=np.complex128)
    max_grid_index = np.full(n_wannier, np.iinfo(np.int64).max, dtype=np.int64)
    dvol = abs(float(np.linalg.det(checkpoint.real_lattice_angstrom))) / float(
        total_grid
    )

    matrix_tasks = [("overlap", -1), ("anomalous", -1)] + [
        ("profile", index) for index in range(len(profiles))
    ]
    executor = (
        ThreadPoolExecutor(max_workers=matrix_workers)
        if matrix_workers > 1
        else None
    )
    chunks = list(range(0, total_grid, chunk_points))
    try:
        for chunk_number, start in enumerate(chunks, start=1):
            stop = min(total_grid, start + chunk_points)
            accumulation_started = time.perf_counter()
            block = wannier[start:stop, :]
            block_indices = np.arange(start, stop, dtype=np.int64)
            block_fractions = raw_grid_fractional_coordinates(block_indices, dimensions)
            coordinates = block_fractions @ checkpoint.real_lattice_angstrom

            absolute_squared = block.real**2 + block.imag**2
            local_positions = np.argmax(absolute_squared, axis=0)
            local_abs2 = absolute_squared[local_positions, np.arange(n_wannier)]
            local_indices = block_indices[local_positions]
            replace = (local_abs2 > max_abs2) | (
                (local_abs2 == max_abs2) & (local_indices < max_grid_index)
            )
            max_abs2[replace] = local_abs2[replace]
            max_value[replace] = block[
                local_positions[replace], np.flatnonzero(replace)
            ]
            max_grid_index[replace] = local_indices[replace]
            del absolute_squared

            block_conjugate = block.conjugate()

            def matrix_contribution(
                task: tuple[str, int],
            ) -> tuple[str, int, np.ndarray]:
                kind, profile_index = task
                if kind == "overlap":
                    contribution_matrix = block_conjugate.T @ block
                elif kind == "anomalous":
                    contribution_matrix = block.T @ block
                else:
                    delta_values = profiles[profile_index].evaluate(coordinates)
                    contribution_matrix = block_conjugate.T @ (
                        delta_values[:, None] * block_conjugate
                    )
                return kind, profile_index, dvol * contribution_matrix

            contributions: Iterable[tuple[str, int, np.ndarray]]
            if executor is None:
                contributions = map(matrix_contribution, matrix_tasks)
            else:
                contributions = executor.map(matrix_contribution, matrix_tasks)
            for kind, profile_index, contribution_matrix in contributions:
                if kind == "overlap":
                    overlap += contribution_matrix
                elif kind == "anomalous":
                    anomalous_overlap += contribution_matrix
                else:
                    delta_matrices[profile_index] += contribution_matrix

            timing["matrix_accumulation_s"] += (
                time.perf_counter() - accumulation_started
            )
            if (
                progress_every > 0
                and (chunk_number % progress_every == 0 or chunk_number == len(chunks))
            ):
                print(
                    f"[buffered] matrix chunk {chunk_number}/{len(chunks)} "
                    f"grid {start}:{stop}",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    estimated_peak_bytes = int(
        total_grid
        * (max_included_bands + 2 * n_wannier)
        * _COMPLEX128.itemsize
        + total_grid * 3 * _FLOAT64.itemsize
    )
    metadata = {
        "kind": "unk_to_delta_partial_v1",
        "compute_mode": "band-major-buffered",
        "rank": 0,
        "world_size": 1,
        "checkpoint": _input_fingerprint(checkpoint.path),
        "unk_directory": str(Path(unk_directory).resolve()),
        "unk_files": [_input_fingerprint(path) for path in unk_paths],
        "dimensions": list(dimensions),
        "num_grid_points": int(total_grid),
        "grid_domain_start": 0,
        "grid_domain_stop": int(total_grid),
        "shard_start": 0,
        "shard_stop": int(total_grid),
        "num_bands": int(checkpoint.num_bands),
        "num_kpoints": int(checkpoint.num_kpoints),
        "mp_grid": [int(value) for value in checkpoint.mp_grid],
        "kpoint_indices_1based": [int(value + 1) for value in selected_kpoints],
        "kpoint_complete": bool(selected_kpoints.size == checkpoint.num_kpoints),
        "num_wannier_checkpoint": int(checkpoint.num_wannier),
        "wannier_indices_1based": [int(value + 1) for value in selected_wannier],
        "profiles": [asdict(profile) for profile in profiles],
        "profile_hash": profile_hash,
        "io_backend": io_backend,
        "chunk_points": int(chunk_points),
        "matrix_workers": int(matrix_workers),
        "dvol_angstrom3": float(dvol),
        "bytes_read": int(bytes_read),
        "estimated_peak_working_set_gib": estimated_peak_bytes / (1024.0**3),
        "timing": {
            **timing,
            "total_s": float(time.perf_counter() - started),
        },
        "thread_environment": {
            name: os.environ.get(name, "")
            for name in (
                "SLURM_CPUS_PER_TASK",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    }
    output = _partial_path(partial_directory, 0, 1)
    _write_npz_atomic(
        output,
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        overlap_raw=overlap,
        anomalous_overlap_raw=anomalous_overlap,
        delta_raw=delta_matrices,
        max_abs2=max_abs2,
        max_value=max_value,
        max_grid_index=max_grid_index,
    )
    print(json.dumps({"partial": str(output.resolve()), **metadata["timing"]}), flush=True)
    return output


def _matrix_stats(matrix: np.ndarray) -> dict[str, Any]:
    diagonal = np.diag(matrix)
    off_diagonal = matrix - np.diag(diagonal)
    return {
        "shape": [int(value) for value in matrix.shape],
        "frobenius": float(np.linalg.norm(matrix)),
        "max_abs": float(np.max(np.abs(matrix))),
        "diagonal_abs_median": float(np.median(np.abs(diagonal))),
        "offdiagonal_frobenius": float(np.linalg.norm(off_diagonal)),
        "symmetry_max_abs": float(np.max(np.abs(matrix - matrix.T))),
        "hermiticity_max_abs": float(np.max(np.abs(matrix - matrix.conjugate().T))),
    }


def _orthonormality_stats(matrix: np.ndarray) -> dict[str, Any]:
    hermitian = 0.5 * (matrix + matrix.conjugate().T)
    identity = np.eye(hermitian.shape[0], dtype=np.complex128)
    difference = hermitian - identity
    diagonal = np.real(np.diag(hermitian))
    off_diagonal = hermitian - np.diag(np.diag(hermitian))
    eigenvalues = np.linalg.eigvalsh(hermitian)
    smallest = float(np.min(eigenvalues))
    largest = float(np.max(eigenvalues))
    return {
        "dimension": int(hermitian.shape[0]),
        "identity_max_abs": float(np.max(np.abs(difference))),
        "identity_relative_frobenius": float(
            np.linalg.norm(difference) / np.sqrt(hermitian.shape[0])
        ),
        "diagonal_min": float(np.min(diagonal)),
        "diagonal_max": float(np.max(diagonal)),
        "offdiagonal_max_abs": float(np.max(np.abs(off_diagonal))),
        "eigenvalue_min": smallest,
        "eigenvalue_max": largest,
        "condition_number": float(largest / smallest) if smallest > 0.0 else None,
        "hermiticity_max_abs": float(
            np.max(np.abs(matrix - matrix.conjugate().T))
        ),
    }


def validate_bvk_pseudo_overlap(
    *,
    checkpoint_path: Path,
    unk_directory: Path,
    output_directory: Path,
    wannier_indices: Optional[np.ndarray] = None,
    io_backend: str = "pread",
) -> Path:
    """Compare exact checkpoint and UNK pseudo-wavefunction BvK overlaps.

    The finite-k Wannier transform is orthonormal over the complete
    Born-von-Karman translation domain. Summing those translated-cell overlaps
    removes all k != k' terms, so the result can be evaluated one k point at a
    time without materializing the full real-space BvK supercell.
    """

    started = time.perf_counter()
    checkpoint = read_wannier_checkpoint(checkpoint_path)
    selected = (
        np.arange(checkpoint.num_wannier, dtype=np.int64)
        if wannier_indices is None
        else np.asarray(wannier_indices, dtype=np.int64)
    )
    if selected.ndim != 1 or selected.size == 0:
        raise ValueError("At least one Wannier function must be selected")
    if np.any(selected < 0) or np.any(selected >= checkpoint.num_wannier):
        raise ValueError("Wannier selection is outside the checkpoint range")

    n_wannier = int(selected.size)
    n_kpoints = int(checkpoint.num_kpoints)
    checkpoint_overlap = np.zeros(
        (n_wannier, n_wannier), dtype=np.complex128
    )
    pseudo_overlap = np.zeros_like(checkpoint_overlap)
    per_kpoint: list[dict[str, Any]] = []
    dimensions: Optional[tuple[int, int, int]] = None
    num_grid_points: Optional[int] = None
    total_bytes_read = 0
    max_included_bands = 0
    timing = {
        "unk_read_s": 0.0,
        "wannier_gemm_s": 0.0,
        "pseudo_gram_s": 0.0,
    }
    unk_files: list[dict[str, Any]] = []

    for kpoint in range(n_kpoints):
        included, combined = checkpoint.combined_coefficients(kpoint, selected)
        max_included_bands = max(max_included_bands, int(included.size))
        exact_k = combined.conjugate().T @ combined
        checkpoint_overlap += exact_k / float(n_kpoints)

        unk_path = Path(unk_directory) / f"UNK{kpoint + 1:05d}.1"
        unk_files.append(_input_fingerprint(unk_path))
        with UnkReader(unk_path, io_backend=io_backend) as reader:
            if reader.header.kpoint_index != kpoint + 1:
                raise ValueError(f"{reader.path}: inconsistent k-point index")
            if reader.header.num_bands < checkpoint.num_bands:
                raise ValueError(f"{reader.path}: insufficient band count")
            if dimensions is None:
                dimensions = reader.header.dimensions
                num_grid_points = reader.header.num_grid_points
            elif reader.header.dimensions != dimensions:
                raise ValueError(f"{reader.path}: inconsistent FFT grid")

            read_started = time.perf_counter()
            periodic = reader.read_block(included, 0, reader.header.num_grid_points)
            timing["unk_read_s"] += time.perf_counter() - read_started
            total_bytes_read += int(reader.bytes_read)

        gemm_started = time.perf_counter()
        transformed = periodic @ combined
        del periodic
        timing["wannier_gemm_s"] += time.perf_counter() - gemm_started

        gram_started = time.perf_counter()
        pseudo_k = (
            transformed.conjugate().T @ transformed
        ) / float(transformed.shape[0])
        del transformed
        timing["pseudo_gram_s"] += time.perf_counter() - gram_started
        pseudo_overlap += pseudo_k / float(n_kpoints)
        per_kpoint.append(
            {
                "kpoint_index_1based": kpoint + 1,
                "num_included_bands": int(included.size),
                "checkpoint_metric": _orthonormality_stats(exact_k),
                "unk_pseudo_cell_average_metric": _orthonormality_stats(pseudo_k),
            }
        )
        print(f"[BvK overlap] k-point {kpoint + 1}/{n_kpoints}", flush=True)

    assert dimensions is not None
    assert num_grid_points is not None
    checkpoint_overlap = 0.5 * (
        checkpoint_overlap + checkpoint_overlap.conjugate().T
    )
    pseudo_overlap = 0.5 * (pseudo_overlap + pseudo_overlap.conjugate().T)

    output_dir = Path(output_directory).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path_out = output_dir / "checkpoint_metric_overlap.npy"
    pseudo_path_out = output_dir / "bvk_pseudo_overlap.npy"
    np.save(checkpoint_path_out, checkpoint_overlap)
    np.save(pseudo_path_out, pseudo_overlap)

    estimated_peak_bytes = int(
        num_grid_points
        * (max_included_bands + n_wannier)
        * _COMPLEX128.itemsize
    )
    summary = {
        "kind": "bvk_pseudo_overlap_validation_v1",
        "formula": (
            "C_pseudo=(1/Nk) sum_k A(k)^dagger "
            "[(1/Ngrid) UNK(k)^dagger UNK(k)] A(k)"
        ),
        "checkpoint": _input_fingerprint(checkpoint.path),
        "unk_directory": str(Path(unk_directory).resolve()),
        "unk_files": unk_files,
        "dimensions": list(dimensions),
        "num_grid_points": int(num_grid_points),
        "num_kpoints": n_kpoints,
        "mp_grid": [int(value) for value in checkpoint.mp_grid],
        "wannier_indices_1based": [int(value + 1) for value in selected],
        "normalization": (
            "VASP UNK periodic pseudo-wavefunctions use a cell-average grid "
            "metric, hence 1/Ngrid rather than cell_volume/Ngrid"
        ),
        "bvk_domain": (
            "The discrete translation sum over prod(mp_grid)=Nk cells has been "
            "performed analytically; k != k' terms cancel exactly."
        ),
        "paw_caveat": (
            "UNK contains smooth PAW pseudo-wavefunctions only. Exact physical "
            "orthonormality requires the PAW one-centre augmentation overlap, "
            "which is present in VASP's overlap machinery but absent from UNK."
        ),
        "checkpoint_metric_file": str(checkpoint_path_out),
        "bvk_pseudo_overlap_file": str(pseudo_path_out),
        "checkpoint_metric_stats": _orthonormality_stats(checkpoint_overlap),
        "bvk_pseudo_overlap_stats": _orthonormality_stats(pseudo_overlap),
        "per_kpoint": per_kpoint,
        "total_unk_payload_bytes_read": int(total_bytes_read),
        "estimated_peak_working_set_gib": estimated_peak_bytes / (1024.0**3),
        "timing": {
            **timing,
            "total_s": float(time.perf_counter() - started),
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary_path


def _lowdin_inverse_sqrt(
    overlap: np.ndarray,
    relative_floor: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    hermitian = 0.5 * (overlap + overlap.conjugate().T)
    eigenvalues, eigenvectors = np.linalg.eigh(hermitian)
    largest = float(np.max(eigenvalues))
    threshold = max(0.0, relative_floor * largest)
    if float(np.min(eigenvalues)) <= threshold:
        raise ValueError(
            "Grid overlap is not safely positive definite: "
            f"min={np.min(eigenvalues):.6e}, threshold={threshold:.6e}"
        )
    inverse_sqrt = (
        eigenvectors * (1.0 / np.sqrt(eigenvalues))[None, :]
    ) @ eigenvectors.conjugate().T
    residual = float(
        np.max(
            np.abs(
                inverse_sqrt.conjugate().T
                @ hermitian
                @ inverse_sqrt
                - np.eye(hermitian.shape[0])
            )
        )
    )
    return inverse_sqrt, eigenvalues, residual


def reduce_partials(
    *,
    partial_directory: Path,
    output_directory: Path,
    lowdin_relative_floor: float = 1.0e-12,
    basis_gauge: str = "checkpoint",
    allow_incomplete_pseudo_grid_diagnostic: bool = False,
) -> Path:
    if basis_gauge not in {"checkpoint", "wannier90-plot-complex"}:
        raise ValueError(f"Unsupported basis gauge: {basis_gauge}")
    partial_dir = Path(partial_directory).resolve()
    candidates = sorted(partial_dir.glob("partial_rank_*_of_*.npz"))
    if not candidates:
        raise FileNotFoundError(f"No partial files found in {partial_dir}")

    reference: Optional[dict[str, Any]] = None
    overlap: Optional[np.ndarray] = None
    anomalous: Optional[np.ndarray] = None
    delta: Optional[np.ndarray] = None
    max_abs2: Optional[np.ndarray] = None
    max_value: Optional[np.ndarray] = None
    max_index: Optional[np.ndarray] = None
    ranks: set[int] = set()
    shard_ranges: list[tuple[int, int]] = []
    timing_rows: list[dict[str, float]] = []
    total_bytes = 0

    invariant_keys = (
        "compute_mode",
        "world_size",
        "checkpoint",
        "unk_directory",
        "unk_files",
        "dimensions",
        "num_grid_points",
        "grid_domain_start",
        "grid_domain_stop",
        "num_bands",
        "num_kpoints",
        "kpoint_indices_1based",
        "kpoint_complete",
        "num_wannier_checkpoint",
        "wannier_indices_1based",
        "profiles",
        "profile_hash",
        "dvol_angstrom3",
    )
    for path in candidates:
        with np.load(path, allow_pickle=False) as payload:
            metadata = json.loads(str(payload["metadata_json"].item()))
            if reference is None:
                reference = metadata
                overlap = np.zeros_like(payload["overlap_raw"])
                anomalous = np.zeros_like(payload["anomalous_overlap_raw"])
                delta = np.zeros_like(payload["delta_raw"])
                max_abs2 = np.full_like(payload["max_abs2"], -np.inf)
                max_value = np.zeros_like(payload["max_value"])
                max_index = np.full_like(
                    payload["max_grid_index"], np.iinfo(np.int64).max
                )
            else:
                for key in invariant_keys:
                    if metadata[key] != reference[key]:
                        raise ValueError(f"Partial {path}: inconsistent metadata key {key}")
            rank = int(metadata["rank"])
            if rank in ranks:
                raise ValueError(f"Duplicate partial rank {rank}")
            ranks.add(rank)
            shard_ranges.append((int(metadata["shard_start"]), int(metadata["shard_stop"])))
            total_bytes += int(metadata["bytes_read"])
            timing_rows.append({key: float(value) for key, value in metadata["timing"].items()})

            assert overlap is not None
            assert anomalous is not None
            assert delta is not None
            assert max_abs2 is not None
            assert max_value is not None
            assert max_index is not None
            overlap += payload["overlap_raw"]
            anomalous += payload["anomalous_overlap_raw"]
            delta += payload["delta_raw"]
            candidate_abs2 = payload["max_abs2"]
            candidate_index = payload["max_grid_index"]
            replace = (candidate_abs2 > max_abs2) | (
                (candidate_abs2 == max_abs2) & (candidate_index < max_index)
            )
            max_abs2[replace] = candidate_abs2[replace]
            max_value[replace] = payload["max_value"][replace]
            max_index[replace] = candidate_index[replace]

    assert reference is not None
    assert overlap is not None
    assert anomalous is not None
    assert delta is not None
    assert max_abs2 is not None
    assert max_value is not None
    assert max_index is not None
    world_size = int(reference["world_size"])
    if ranks != set(range(world_size)):
        raise ValueError(f"Expected ranks 0..{world_size - 1}, found {sorted(ranks)}")
    expected_ranges = [
        _balanced_slice(
            int(reference["grid_domain_start"]),
            int(reference["grid_domain_stop"]),
            rank,
            world_size,
        )
        for rank in range(world_size)
    ]
    if sorted(shard_ranges) != sorted(expected_ranges):
        raise ValueError("Partial grid ranges are incomplete or overlapping")
    if np.any(max_abs2 <= 0.0):
        raise ValueError("At least one Wannier function has no nonzero phase anchor")

    input_coverage_complete = bool(
        int(reference["grid_domain_start"]) == 0
        and int(reference["grid_domain_stop"]) == int(reference["num_grid_points"])
        and bool(reference["kpoint_complete"])
    )
    mp_grid = reference.get("mp_grid")
    bvk_cell_count = (
        int(np.prod(np.asarray(mp_grid, dtype=np.int64)))
        if mp_grid is not None
        else int(reference["num_kpoints"])
    )
    production_blockers = [
        (
            "The UNK files contain smooth PAW pseudo-wavefunctions only; the "
            "one-centre PAW contribution to the pairing operator is absent."
        )
    ]
    if bvk_cell_count > 1:
        production_blockers.insert(
            0,
            (
                "Only one DFT-cell FFT grid was integrated, but the finite-k "
                f"Wannier functions are normalized over {bvk_cell_count} "
                "Born-von-Karman translated cells."
            ),
        )
    if not input_coverage_complete:
        production_blockers.insert(
            0,
            (
                "The selected grid or k-point input does not cover even the "
                "requested diagnostic domain."
            ),
        )
    if not allow_incomplete_pseudo_grid_diagnostic:
        raise ValueError(
            "Refusing to reduce an incomplete pseudo-grid pairing operator. "
            + " ".join(production_blockers)
            + " Löwdin normalization cannot repair either omission. Use "
            "--allow-incomplete-pseudo-grid-diagnostic only for numerical "
            "implementation checks, never for BdG or pinning energies."
        )

    phase = max_value / np.sqrt(max_abs2)
    overlap_plot_gauge = phase[:, None] * overlap * phase.conjugate()[None, :]
    anomalous_plot_gauge = (
        phase.conjugate()[:, None]
        * anomalous
        * phase.conjugate()[None, :]
    )
    delta_plot_gauge = phase[None, :, None] * delta * phase[None, None, :]

    if basis_gauge == "checkpoint":
        overlap_basis = overlap
        anomalous_basis = anomalous
        delta_basis = delta
        basis_transform = "identity; output remains in the checkpoint/.hr Wannier gauge"
    else:
        overlap_basis = overlap_plot_gauge
        anomalous_basis = anomalous_plot_gauge
        delta_basis = delta_plot_gauge
        basis_transform = (
            "W_plot=W_checkpoint diag(conj(anchor_phase)); H0 must be transformed by "
            "the same diagonal unitary before combining it with these matrices"
        )

    overlap_hermiticity_before = float(
        np.max(np.abs(overlap_basis - overlap_basis.conjugate().T))
    )
    overlap_basis = 0.5 * (overlap_basis + overlap_basis.conjugate().T)
    delta_symmetry_before = [
        float(np.max(np.abs(matrix - matrix.T))) for matrix in delta_basis
    ]
    for index, matrix in enumerate(delta_basis):
        scale = max(float(np.max(np.abs(matrix))), 1.0e-30)
        if delta_symmetry_before[index] > 1.0e-9 * scale:
            raise ValueError(
                f"Profile {reference['profiles'][index]['name']}: pairing matrix is not symmetric"
            )
        delta_basis[index] = 0.5 * (matrix + matrix.T)

    inverse_sqrt, overlap_eigenvalues, identity_residual = _lowdin_inverse_sqrt(
        overlap_basis, lowdin_relative_floor
    )
    delta_lowdin = np.empty_like(delta_basis)
    for index, matrix in enumerate(delta_basis):
        delta_lowdin[index] = (
            inverse_sqrt.conjugate().T @ matrix @ inverse_sqrt.conjugate()
        )
        delta_lowdin[index] = 0.5 * (
            delta_lowdin[index] + delta_lowdin[index].T
        )

    # This is the constant real-space pairing operator in the W90 phase-fixed gauge.
    constant_pairing = anomalous_basis.conjugate()
    constant_pairing_lowdin = (
        inverse_sqrt.conjugate().T
        @ constant_pairing
        @ inverse_sqrt.conjugate()
    )
    constant_identity_distance = float(
        np.max(
            np.abs(
                constant_pairing_lowdin
                - np.eye(constant_pairing_lowdin.shape[0], dtype=np.complex128)
            )
        )
    )
    # Diagnose the information discarded by Wannier90 XSF, without changing basis.
    total_norm = np.maximum(np.real(np.diag(overlap_plot_gauge)), 0.0)
    imaginary_norm = np.maximum(
        0.5 * (total_norm - np.real(np.diag(anomalous_plot_gauge))), 0.0
    )
    imaginary_fraction_per_wannier = np.divide(
        imaginary_norm,
        total_norm,
        out=np.zeros_like(imaginary_norm),
        where=total_norm > 0.0,
    )

    output_dir = Path(output_directory).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "overlap_basis.npy", overlap_basis)
    np.save(output_dir / "anomalous_overlap_basis.npy", anomalous_basis)
    np.save(output_dir / "lowdin_inverse_sqrt.npy", inverse_sqrt)
    np.save(output_dir / "wannier90_phase_anchors.npy", phase)
    np.save(output_dir / "wannier90_phase_anchor_raw_grid_indices.npy", max_index)
    np.save(
        output_dir / "constant_pairing_lowdin_dimensionless.npy",
        constant_pairing_lowdin,
    )

    profile_summaries: dict[str, Any] = {}
    for index, profile_data in enumerate(reference["profiles"]):
        name = str(profile_data["name"])
        profile_dir = output_dir / "profiles" / name
        profile_dir.mkdir(parents=True, exist_ok=True)
        raw_path = profile_dir / "delta_raw_ev.npy"
        lowdin_path = profile_dir / "delta_lowdin_ev.npy"
        np.save(raw_path, delta_basis[index])
        np.save(lowdin_path, delta_lowdin[index])
        profile_summaries[name] = {
            "profile": profile_data,
            "delta_raw_file": str(raw_path),
            "delta_lowdin_file": str(lowdin_path),
            "status": "incomplete_pseudo_grid_diagnostic_only",
            "symmetry_before_enforcement_max_abs_ev": delta_symmetry_before[index],
            "raw_stats": _matrix_stats(delta_basis[index]),
            "lowdin_stats": _matrix_stats(delta_lowdin[index]),
        }

    summary = {
        "kind": "unk_to_delta_reduction_v1",
        "formula": "Delta_ij = integral w_i*(r) Delta(r) w_j*(r) dr",
        "wannier_contraction": "A(k)=Uopt(k)@U(k); W=sum_k exp(+2pi i k.r) UNK(k)@A(k)/Nk",
        "basis_gauge": basis_gauge,
        "basis_transform": basis_transform,
        "phase_convention": (
            "Wannier90 plot_wannier maximum-modulus phases are saved as diagnostics; "
            "they are applied only for basis_gauge=wannier90-plot-complex"
        ),
        "xsf_real_projection": (
            "not applied: XSF writes only Re(W_plot), which is not a unitary gauge "
            "transformation when Im(W_plot) is nonzero"
        ),
        "pairing_normalization": (
            "diagnostic only: Delta_lowdin=C^-1/2^dagger Delta C^-1/2*; "
            "this does not restore a missing BvK domain or PAW augmentation"
        ),
        "source": reference,
        "world_size": world_size,
        "partial_files": [str(path) for path in candidates],
        "grid_complete": bool(
            int(reference["grid_domain_start"]) == 0
            and int(reference["grid_domain_stop"]) == int(reference["num_grid_points"])
        ),
        "kpoint_complete": bool(reference["kpoint_complete"]),
        "input_coverage_complete": input_coverage_complete,
        "physical_input_complete": False,
        "production_pairing_operator_complete": False,
        "production_use_allowed": False,
        "diagnostic_override_used": True,
        "integration_domain": {
            "integrated_dft_cells": 1,
            "required_bvk_cells": bvk_cell_count,
            "bvk_domain_complete": bool(bvk_cell_count == 1),
        },
        "paw_one_centre_pairing_augmentation_included": False,
        "production_blockers": production_blockers,
        "total_unk_payload_bytes_read": total_bytes,
        "rank_total_time_s": [row["total_s"] for row in timing_rows],
        "critical_rank_total_time_s": float(max(row["total_s"] for row in timing_rows)),
        "overlap_hermiticity_before_enforcement_max_abs": overlap_hermiticity_before,
        "overlap_eigenvalue_min": float(np.min(overlap_eigenvalues)),
        "overlap_eigenvalue_max": float(np.max(overlap_eigenvalues)),
        "overlap_condition_number": float(
            np.max(overlap_eigenvalues) / np.min(overlap_eigenvalues)
        ),
        "lowdin_identity_max_abs": identity_residual,
        "constant_pairing_lowdin_minus_identity_max_abs": constant_identity_distance,
        "constant_pairing_identity_note": (
            "A constant scalar Delta gives Delta*(integral W^T W)^* in the "
            "checkpoint gauge; identity is expected only in a real orthonormal gauge."
        ),
        "phase_fixed_imaginary_norm_fraction_total": float(
            np.sum(imaginary_norm) / np.sum(total_norm)
        ),
        "phase_fixed_imaginary_norm_fraction_max_wannier": float(
            np.max(imaginary_fraction_per_wannier)
        ),
        "profiles": profile_summaries,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return summary_path


def validate_against_xsf_memmap(
    *,
    checkpoint_path: Path,
    unk_directory: Path,
    xsf_values_npy: Path,
    wannier_indices: np.ndarray,
    output_json: Path,
    points_each_side: int = 2,
    io_backend: str = "pread",
) -> Path:
    checkpoint = read_wannier_checkpoint(checkpoint_path)
    selected = np.asarray(wannier_indices, dtype=np.int64)
    reference = np.load(Path(xsf_values_npy).resolve(), mmap_mode="r")
    if reference.ndim != 2 or reference.shape[0] < checkpoint.num_wannier:
        raise ValueError("XSF memmap shape is incompatible with the checkpoint")

    maximum_output_indices = np.asarray(
        [int(np.argmax(np.abs(reference[index]))) for index in selected],
        dtype=np.int64,
    )
    sample_indices: set[int] = set()
    for maximum in maximum_output_indices:
        for offset in range(-points_each_side, points_each_side + 1):
            sample_indices.add(
                min(max(0, int(maximum) + offset), int(reference.shape[1]) - 1)
            )
    output_indices = np.asarray(sorted(sample_indices), dtype=np.int64)
    direct, header = reconstruct_points(
        checkpoint_path,
        unk_directory,
        output_indices,
        selected,
        io_backend=io_backend,
    )
    if header.num_grid_points != reference.shape[1]:
        raise ValueError("XSF memmap grid size differs from UNK")

    rows: dict[str, Any] = {}
    for column, wannier_index in enumerate(selected):
        anchor_output = int(maximum_output_indices[column])
        anchor_position = int(np.flatnonzero(output_indices == anchor_output)[0])
        anchor = direct[anchor_position, column]
        if abs(anchor) == 0.0:
            raise ValueError(f"Wannier {wannier_index + 1}: zero phase anchor")
        phase = anchor / abs(anchor)
        phase_fixed = direct[:, column] / phase
        expected = np.asarray(reference[wannier_index, output_indices], dtype=np.float64)
        difference = phase_fixed.real - expected
        scale = max(float(np.max(np.abs(expected))), 1.0e-30)
        rows[str(int(wannier_index + 1))] = {
            "anchor_output_grid_index": anchor_output,
            "anchor_raw_grid_index": int(
                output_to_raw_grid_indices(
                    np.asarray([anchor_output], dtype=np.int64), header.dimensions
                )[0]
            ),
            "reference_anchor_value": float(reference[wannier_index, anchor_output]),
            "direct_anchor_abs": float(abs(anchor)),
            "phase_real": float(phase.real),
            "phase_imag": float(phase.imag),
            "sample_count": int(output_indices.size),
            "real_max_abs_error": float(np.max(np.abs(difference))),
            "real_rms_error": float(np.sqrt(np.mean(difference**2))),
            "real_max_relative_to_sample_scale": float(
                np.max(np.abs(difference)) / scale
            ),
            "imag_max_relative_to_sample_scale": float(
                np.max(np.abs(phase_fixed.imag)) / scale
            ),
        }

    payload = {
        "kind": "unk_reconstruction_vs_wannier90_xsf",
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "unk_directory": str(Path(unk_directory).resolve()),
        "xsf_values_npy": str(Path(xsf_values_npy).resolve()),
        "dimensions": list(header.dimensions),
        "sample_output_grid_indices": [int(value) for value in output_indices],
        "wannier": rows,
        "overall_real_max_abs_error": float(
            max(row["real_max_abs_error"] for row in rows.values())
        ),
        "overall_imag_max_relative_to_sample_scale": float(
            max(row["imag_max_relative_to_sample_scale"] for row in rows.values())
        ),
        "xsf_text_precision_note": "Wannier90 XSF uses 6e13.5 text formatting.",
    }
    destination = Path(output_json).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    return destination


def _rank_and_world(rank: Optional[int], world_size: Optional[int]) -> tuple[int, int]:
    resolved_rank = int(os.environ.get("SLURM_PROCID", "0")) if rank is None else rank
    resolved_world = (
        int(os.environ.get("SLURM_NTASKS", "1")) if world_size is None else world_size
    )
    if resolved_world <= 0 or not 0 <= resolved_rank < resolved_world:
        raise ValueError("Invalid rank/world size")
    return resolved_rank, resolved_world


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pinning-unk-delta",
        description="Block-parallel direct Wannier90 UNK-to-pairing-matrix contraction.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="inspect checkpoint and UNK metadata")
    inspect_parser.add_argument("--checkpoint", type=Path, required=True)
    inspect_parser.add_argument("--unk-dir", type=Path, required=True)

    compute_parser = subparsers.add_parser("compute", help="compute one deterministic grid shard")
    compute_parser.add_argument("--checkpoint", type=Path, required=True)
    compute_parser.add_argument("--unk-dir", type=Path, required=True)
    compute_parser.add_argument("--profiles", type=Path, required=True)
    compute_parser.add_argument("--partial-dir", type=Path, required=True)
    compute_parser.add_argument("--rank", type=int)
    compute_parser.add_argument("--world-size", type=int)
    compute_parser.add_argument("--chunk-points", type=int, default=65536)
    compute_parser.add_argument("--io-backend", choices=("mmap", "pread"), default="mmap")
    compute_parser.add_argument("--wannier-indices")
    compute_parser.add_argument("--grid-start", type=int, default=0)
    compute_parser.add_argument("--grid-stop", type=int)
    compute_parser.add_argument("--progress-every", type=int, default=1)

    buffered_parser = subparsers.add_parser(
        "compute-buffered",
        help="read each retained band sequentially and keep the full Wannier grid in RAM",
    )
    buffered_parser.add_argument("--checkpoint", type=Path, required=True)
    buffered_parser.add_argument("--unk-dir", type=Path, required=True)
    buffered_parser.add_argument("--profiles", type=Path, required=True)
    buffered_parser.add_argument("--partial-dir", type=Path, required=True)
    buffered_parser.add_argument("--chunk-points", type=int, default=65536)
    buffered_parser.add_argument("--io-backend", choices=("mmap", "pread"), default="pread")
    buffered_parser.add_argument("--wannier-indices")
    buffered_parser.add_argument("--kpoint-indices")
    buffered_parser.add_argument(
        "--matrix-workers",
        type=int,
        default=1,
        help="concurrent overlap/pairing BLAS calls; divide BLAS threads among workers",
    )
    buffered_parser.add_argument("--progress-every", type=int, default=1)

    reduce_parser = subparsers.add_parser(
        "reduce",
        help="reduce pseudo-grid partials as an explicitly incomplete diagnostic",
    )
    reduce_parser.add_argument("--partial-dir", type=Path, required=True)
    reduce_parser.add_argument("--output-dir", type=Path, required=True)
    reduce_parser.add_argument("--lowdin-relative-floor", type=float, default=1.0e-12)
    reduce_parser.add_argument(
        "--basis-gauge",
        choices=("checkpoint", "wannier90-plot-complex"),
        default="checkpoint",
        help=(
            "checkpoint is directly compatible with Wannier90 .hr; "
            "plot gauge requires transforming H0"
        ),
    )
    reduce_parser.add_argument(
        "--allow-incomplete-pseudo-grid-diagnostic",
        action="store_true",
        help=(
            "allow one-cell, no-PAW diagnostic matrices; these must not be used "
            "for BdG or pinning energies"
        ),
    )

    validate_parser = subparsers.add_parser(
        "validate-xsf", help="compare selected reconstructed values with saved W90 XSF values"
    )
    validate_parser.add_argument("--checkpoint", type=Path, required=True)
    validate_parser.add_argument("--unk-dir", type=Path, required=True)
    validate_parser.add_argument("--xsf-values-npy", type=Path, required=True)
    validate_parser.add_argument("--wannier-indices", required=True)
    validate_parser.add_argument("--output-json", type=Path, required=True)
    validate_parser.add_argument("--points-each-side", type=int, default=2)
    validate_parser.add_argument("--io-backend", choices=("mmap", "pread"), default="pread")

    bvk_parser = subparsers.add_parser(
        "validate-bvk-overlap",
        help="compare exact checkpoint and UNK pseudo-wavefunction BvK overlaps",
    )
    bvk_parser.add_argument("--checkpoint", type=Path, required=True)
    bvk_parser.add_argument("--unk-dir", type=Path, required=True)
    bvk_parser.add_argument("--output-dir", type=Path, required=True)
    bvk_parser.add_argument("--wannier-indices")
    bvk_parser.add_argument(
        "--io-backend", choices=("mmap", "pread"), default="pread"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "inspect":
        checkpoint = read_wannier_checkpoint(args.checkpoint)
        with UnkReader(
            args.unk_dir / "UNK00001.1", io_backend="pread"
        ) as first_unk:
            payload = {
                "checkpoint": str(checkpoint.path),
                "header": checkpoint.header,
                "num_bands": checkpoint.num_bands,
                "num_wannier": checkpoint.num_wannier,
                "num_kpoints": checkpoint.num_kpoints,
                "mp_grid": checkpoint.mp_grid.tolist(),
                "have_disentangled": checkpoint.have_disentangled,
                "ndimwin": checkpoint.ndimwin.tolist(),
                "real_lattice_angstrom": checkpoint.real_lattice_angstrom.tolist(),
                "unk_dimensions": list(first_unk.header.dimensions),
                "unk_num_bands": first_unk.header.num_bands,
                "unk_grid_points": first_unk.header.num_grid_points,
            }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "compute":
        checkpoint = read_wannier_checkpoint(args.checkpoint)
        selected = parse_wannier_indices(args.wannier_indices, checkpoint.num_wannier)
        profiles, profile_hash = load_profiles(args.profiles)
        rank, world_size = _rank_and_world(args.rank, args.world_size)
        compute_shard(
            checkpoint_path=args.checkpoint,
            unk_directory=args.unk_dir,
            profiles=profiles,
            profile_hash=profile_hash,
            partial_directory=args.partial_dir,
            rank=rank,
            world_size=world_size,
            chunk_points=args.chunk_points,
            io_backend=args.io_backend,
            wannier_indices=selected,
            grid_start=args.grid_start,
            grid_stop=args.grid_stop,
            progress_every=args.progress_every,
        )
        return 0

    if args.command == "reduce":
        reduce_partials(
            partial_directory=args.partial_dir,
            output_directory=args.output_dir,
            lowdin_relative_floor=args.lowdin_relative_floor,
            basis_gauge=args.basis_gauge,
            allow_incomplete_pseudo_grid_diagnostic=(
                args.allow_incomplete_pseudo_grid_diagnostic
            ),
        )
        return 0

    if args.command == "compute-buffered":
        checkpoint = read_wannier_checkpoint(args.checkpoint)
        selected_wannier = parse_wannier_indices(
            args.wannier_indices, checkpoint.num_wannier
        )
        selected_kpoints = parse_kpoint_indices(
            args.kpoint_indices, checkpoint.num_kpoints
        )
        profiles, profile_hash = load_profiles(args.profiles)
        compute_buffered(
            checkpoint_path=args.checkpoint,
            unk_directory=args.unk_dir,
            profiles=profiles,
            profile_hash=profile_hash,
            partial_directory=args.partial_dir,
            chunk_points=args.chunk_points,
            io_backend=args.io_backend,
            wannier_indices=selected_wannier,
            kpoint_indices=selected_kpoints,
            matrix_workers=args.matrix_workers,
            progress_every=args.progress_every,
        )
        return 0

    if args.command == "validate-xsf":
        checkpoint = read_wannier_checkpoint(args.checkpoint)
        selected = parse_wannier_indices(args.wannier_indices, checkpoint.num_wannier)
        validate_against_xsf_memmap(
            checkpoint_path=args.checkpoint,
            unk_directory=args.unk_dir,
            xsf_values_npy=args.xsf_values_npy,
            wannier_indices=selected,
            output_json=args.output_json,
            points_each_side=args.points_each_side,
            io_backend=args.io_backend,
        )
        return 0

    if args.command == "validate-bvk-overlap":
        checkpoint = read_wannier_checkpoint(args.checkpoint)
        selected = parse_wannier_indices(
            args.wannier_indices, checkpoint.num_wannier
        )
        validate_bvk_pseudo_overlap(
            checkpoint_path=args.checkpoint,
            unk_directory=args.unk_dir,
            output_directory=args.output_dir,
            wannier_indices=selected,
            io_backend=args.io_backend,
        )
        return 0
    raise ValueError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
