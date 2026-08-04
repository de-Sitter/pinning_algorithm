from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


WavecarType = Literal["std"]


@dataclass
class KpointRecord:
    nplane: int
    kpoint: np.ndarray
    band_table: np.ndarray


class StreamingWavecar:
    """Streaming reader for non-SOC ``vasp_std`` WAVECAR files.

    This intentionally reads only the pieces needed by the cross-overlap
    postprocessor: header metadata, per-k-point band tables, G-vector lists, and
    selected plane-wave coefficient rows.  It does not attempt to parse PAW
    augmentation data, because that information is not stored in WAVECAR alone.
    """

    _C = 0.262465831

    def __init__(self, path: str | Path, *, vasp_type: WavecarType = "std") -> None:
        self.path = Path(path)
        self.vasp_type = vasp_type
        if vasp_type != "std":
            raise NotImplementedError("StreamingWavecar currently supports only vasp_std WAVECAR files.")
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        with self.path.open("rb") as handle:
            recl, spin, rtag = np.fromfile(handle, dtype=np.float64, count=3).astype(int)
            if rtag not in (45200, 45210, 53300, 53310):
                raise ValueError(f"Unsupported WAVECAR rtag {rtag} in {self.path}.")
            handle.seek(int(recl))
            nk, nb = np.fromfile(handle, dtype=np.float64, count=2).astype(int)
            encut = float(np.fromfile(handle, dtype=np.float64, count=1)[0])
            cell = np.fromfile(handle, dtype=np.float64, count=9).reshape((3, 3))
            efermi = float(np.fromfile(handle, dtype=np.float64, count=1)[0])

        self.recl = int(recl)
        self.recl8 = int(recl // 8)
        self.spin = int(spin)
        self.rtag = int(rtag)
        self.nk = int(nk)
        self.nb = int(nb)
        self.encut = float(encut)
        self.cell = np.asarray(cell, dtype=float)
        self.efermi = float(efermi)
        if self.spin != 1:
            raise NotImplementedError(f"Expected ISPIN=1 WAVECAR, got spin={self.spin}.")

        self.volume = float(np.dot(self.cell[0], np.cross(self.cell[1], self.cell[2])))
        reciprocal = np.array(
            [
                np.cross(self.cell[1], self.cell[2]),
                np.cross(self.cell[2], self.cell[0]),
                np.cross(self.cell[0], self.cell[1]),
            ],
            dtype=float,
        )
        self.reciprocal = 2.0 * np.pi * reciprocal / self.volume
        self._nbmax = self._generate_nbmax()
        self._metadata: dict[int, KpointRecord] = {}
        self._gpoints: dict[int, np.ndarray] = {}

    @property
    def coeff_dtype(self) -> np.dtype:
        if self.rtag in (45200, 53300):
            return np.dtype(np.complex64)
        return np.dtype(np.complex128)

    @property
    def precision_label(self) -> str:
        return "single" if self.coeff_dtype == np.dtype(np.complex64) else "double"

    def header_summary(self) -> dict[str, object]:
        return {
            "path": str(self.path.resolve()),
            "recl": int(self.recl),
            "spin": int(self.spin),
            "rtag": int(self.rtag),
            "precision": self.precision_label,
            "nk": int(self.nk),
            "nb": int(self.nb),
            "encut_ev": float(self.encut),
            "efermi_ev": float(self.efermi),
            "cell": self.cell.tolist(),
            "volume_ang3": float(self.volume),
        }

    def _record_index(self, k_index: int, band_index: int | None = None, *, spin_index: int = 0) -> int:
        if not (0 <= spin_index < self.spin):
            raise IndexError(spin_index)
        if not (0 <= k_index < self.nk):
            raise IndexError(k_index)
        base = 2 + spin_index * self.nk * (1 + self.nb) + k_index * (1 + self.nb)
        if band_index is None:
            return base
        if not (0 <= band_index < self.nb):
            raise IndexError(band_index)
        return base + 1 + int(band_index)

    def _record_offset(self, k_index: int, band_index: int | None = None, *, spin_index: int = 0) -> int:
        return self._record_index(k_index, band_index, spin_index=spin_index) * self.recl

    def read_kpoint_record(self, k_index: int) -> KpointRecord:
        if k_index in self._metadata:
            return self._metadata[k_index]
        with self.path.open("rb") as handle:
            handle.seek(self._record_offset(k_index))
            nplane = int(np.fromfile(handle, dtype=np.float64, count=1)[0])
            kpoint = np.fromfile(handle, dtype=np.float64, count=3)
            band_table = np.fromfile(handle, dtype=np.float64, count=3 * self.nb).reshape((self.nb, 3))
        record = KpointRecord(
            nplane=nplane,
            kpoint=np.asarray(kpoint, dtype=float),
            band_table=np.asarray(band_table, dtype=float),
        )
        gpoints = self.generate_gpoints(record.kpoint)
        if len(gpoints) != nplane:
            raise ValueError(
                f"Generated {len(gpoints)} G-vectors but WAVECAR k={k_index} has nplane={nplane}. "
                "Check vasp_type/ENCUT/cell conventions."
            )
        self._metadata[k_index] = record
        self._gpoints[k_index] = gpoints
        return record

    def energies(self, k_index: int) -> np.ndarray:
        return np.asarray(self.read_kpoint_record(k_index).band_table[:, 0], dtype=float)

    def occupations(self, k_index: int) -> np.ndarray:
        return np.asarray(self.read_kpoint_record(k_index).band_table[:, 2], dtype=float)

    def kpoints_header_only(self) -> np.ndarray:
        """Read only the k-point coordinates from WAVECAR records.

        This avoids generating and validating the full G-vector lists, which is
        useful for cheap compatibility gates before expensive PAW export jobs.
        """

        out = np.empty((self.nk, 3), dtype=float)
        with self.path.open("rb") as handle:
            for k_index in range(self.nk):
                handle.seek(self._record_offset(k_index))
                record_head = np.fromfile(handle, dtype=np.float64, count=4)
                if record_head.size != 4:
                    raise IOError(f"Short WAVECAR k-point header read for k={k_index} in {self.path}.")
                out[k_index] = record_head[1:4]
        return out

    def kpoints(self) -> np.ndarray:
        return np.vstack([self.read_kpoint_record(k).kpoint for k in range(self.nk)])

    def gpoints(self, k_index: int) -> np.ndarray:
        self.read_kpoint_record(k_index)
        return self._gpoints[k_index]

    def read_coefficients(
        self,
        k_index: int,
        bands: np.ndarray | list[int] | range | None = None,
        *,
        output_dtype: np.dtype | type = np.complex128,
    ) -> np.ndarray:
        record = self.read_kpoint_record(k_index)
        if bands is None:
            band_indices = np.arange(self.nb, dtype=int)
        else:
            band_indices = np.asarray(list(bands), dtype=int)
        if band_indices.ndim != 1:
            raise ValueError("bands must be a one-dimensional sequence of zero-based band indices.")
        out = np.empty((int(band_indices.size), int(record.nplane)), dtype=output_dtype)
        read_dtype = self.coeff_dtype
        with self.path.open("rb") as handle:
            for row, band in enumerate(band_indices):
                if not (0 <= int(band) < self.nb):
                    raise IndexError(int(band))
                handle.seek(self._record_offset(k_index, int(band)))
                data = np.fromfile(handle, dtype=read_dtype, count=int(record.nplane))
                if data.size != record.nplane:
                    raise IOError(f"Short WAVECAR read for k={k_index}, band={band}: {data.size}/{record.nplane}.")
                out[row] = data.astype(output_dtype, copy=False)
        return out

    def _generate_nbmax(self) -> np.ndarray:
        b = self.reciprocal
        bmag = np.linalg.norm(b, axis=1)

        phi12 = np.arccos(np.dot(b[0], b[1]) / (bmag[0] * bmag[1]))
        sphi123 = np.dot(b[2], np.cross(b[0], b[1])) / (bmag[2] * np.linalg.norm(np.cross(b[0], b[1])))
        nbmax_a = np.sqrt(self.encut * self._C) / bmag
        nbmax_a[0] /= np.abs(np.sin(phi12))
        nbmax_a[1] /= np.abs(np.sin(phi12))
        nbmax_a[2] /= np.abs(sphi123)
        nbmax_a += 1.0

        phi13 = np.arccos(np.dot(b[0], b[2]) / (bmag[0] * bmag[2]))
        sphi123 = np.dot(b[1], np.cross(b[0], b[2])) / (bmag[1] * np.linalg.norm(np.cross(b[0], b[2])))
        nbmax_b = np.sqrt(self.encut * self._C) / bmag
        nbmax_b[0] /= np.abs(np.sin(phi13))
        nbmax_b[1] /= np.abs(sphi123)
        nbmax_b[2] /= np.abs(np.sin(phi13))
        nbmax_b += 1.0

        phi23 = np.arccos(np.dot(b[1], b[2]) / (bmag[1] * bmag[2]))
        sphi123 = np.dot(b[0], np.cross(b[1], b[2])) / (bmag[0] * np.linalg.norm(np.cross(b[1], b[2])))
        nbmax_c = np.sqrt(self.encut * self._C) / bmag
        nbmax_c[0] /= np.abs(sphi123)
        nbmax_c[1] /= np.abs(np.sin(phi23))
        nbmax_c[2] /= np.abs(np.sin(phi23))
        nbmax_c += 1.0

        return np.max([nbmax_a, nbmax_b, nbmax_c], axis=0).astype(int)

    def generate_gpoints(self, kpoint: np.ndarray) -> np.ndarray:
        points: list[np.ndarray] = []
        for iz in range(2 * self._nbmax[2] + 1):
            g3 = iz - 2 * self._nbmax[2] - 1 if iz > self._nbmax[2] else iz
            for iy in range(2 * self._nbmax[1] + 1):
                g2 = iy - 2 * self._nbmax[1] - 1 if iy > self._nbmax[1] else iy
                for ix in range(2 * self._nbmax[0] + 1):
                    g1 = ix - 2 * self._nbmax[0] - 1 if ix > self._nbmax[0] else ix
                    gvec = np.array([g1, g2, g3], dtype=int)
                    cart = (np.asarray(kpoint, dtype=float) + gvec) @ self.reciprocal
                    energy = float(np.linalg.norm(cart) ** 2 / self._C)
                    if self.encut > energy:
                        points.append(gvec)
        return np.asarray(points, dtype=int)


def align_coefficients_to_common_gvectors(
    g_left: np.ndarray,
    c_left: np.ndarray,
    g_right: np.ndarray,
    c_right: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return coefficient blocks restricted to a common ordered G-vector set."""

    if np.array_equal(g_left, g_right):
        return c_left, c_right, g_left, "identical_order"
    left_map = {tuple(int(x) for x in row): idx for idx, row in enumerate(np.asarray(g_left, dtype=int))}
    right_map = {tuple(int(x) for x in row): idx for idx, row in enumerate(np.asarray(g_right, dtype=int))}
    common_keys = [key for key in left_map if key in right_map]
    if not common_keys:
        raise ValueError("The two WAVECAR k-point G-vector sets have no common entries.")
    left_idx = np.asarray([left_map[key] for key in common_keys], dtype=int)
    right_idx = np.asarray([right_map[key] for key in common_keys], dtype=int)
    common = np.asarray(common_keys, dtype=int)
    return c_left[:, left_idx], c_right[:, right_idx], common, "matched_by_integer_gvectors"
