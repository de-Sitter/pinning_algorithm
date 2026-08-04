from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


PAW_OVERLAP_MAGIC = 20260429
PAW_OVERLAP_VERSION = 1


class PawOverlapBackendFormatError(ValueError):
    pass


@dataclass(frozen=True)
class PawOverlapBlock:
    spin: int
    k_index: int
    matrix: np.ndarray

    @property
    def nb(self) -> int:
        return int(self.matrix.shape[0])


@dataclass(frozen=True)
class PawOverlapBinary:
    path: Path
    magic: int
    version: int
    nspin: int
    nk: int
    nb_write: int
    nb_tot: int
    read_alternative_wavecar: bool
    blocks: tuple[PawOverlapBlock, ...]

    @property
    def block_count(self) -> int:
        return len(self.blocks)

    def block_by_spin_k(self, spin: int, k_index: int) -> PawOverlapBlock:
        for block in self.blocks:
            if block.spin == spin and block.k_index == k_index:
                return block
        raise KeyError(f"No PAW overlap block for spin={spin}, k_index={k_index}.")


def matrix_delta_from_identity(mat: np.ndarray) -> dict[str, float]:
    if mat.ndim != 2:
        raise ValueError(f"Expected a matrix, got shape {mat.shape}.")
    eye = np.eye(mat.shape[0], mat.shape[1], dtype=mat.dtype)
    delta = mat - eye
    diag = np.diag(mat)
    offdiag = delta.copy()
    for i in range(min(offdiag.shape)):
        offdiag[i, i] = 0.0
    return {
        "max_abs": float(np.max(np.abs(delta))) if delta.size else 0.0,
        "frobenius": float(np.linalg.norm(delta)),
        "diag_abs_max": float(np.max(np.abs(diag - 1.0))) if diag.size else 0.0,
        "offdiag_abs_max": float(np.max(np.abs(offdiag))) if offdiag.size else 0.0,
    }


def hermitian_stats(mat: np.ndarray) -> dict[str, float]:
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {mat.shape}.")
    diff = mat - mat.conjugate().T
    return {
        "max_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "frobenius": float(np.linalg.norm(diff)),
    }


def _read_exact(buffer: memoryview, offset: int, nbytes: int, label: str) -> tuple[memoryview, int]:
    end = offset + nbytes
    if end > len(buffer):
        raise PawOverlapBackendFormatError(
            f"Truncated PIN_PAW_OVERLAP binary while reading {label}: "
            f"need bytes [{offset}, {end}), file has {len(buffer)} bytes."
        )
    return buffer[offset:end], end


def _read_int32(buffer: memoryview, offset: int, count: int, label: str, endian: str) -> tuple[np.ndarray, int]:
    itemsize = np.dtype(endian + "i4").itemsize
    chunk, offset = _read_exact(buffer, offset, count * itemsize, label)
    values = np.frombuffer(chunk, dtype=endian + "i4", count=count).astype(np.int64, copy=True)
    return values, offset


def _read_float64(buffer: memoryview, offset: int, count: int, label: str, endian: str) -> tuple[np.ndarray, int]:
    itemsize = np.dtype(endian + "f8").itemsize
    chunk, offset = _read_exact(buffer, offset, count * itemsize, label)
    values = np.frombuffer(chunk, dtype=endian + "f8", count=count).astype(np.float64, copy=True)
    return values, offset


def read_paw_overlap_binary(path: str | Path, *, endian: str = "<") -> PawOverlapBinary:
    """Read the VASP PAW overlap backend stream binary.

    The writer in ``paw_cross_overlap_backend.F`` uses unformatted stream IO:
    seven int32 header values, then for every spin/k block three int32 values
    followed by column-major real/imag float64 pairs.
    """

    path = Path(path)
    raw = path.read_bytes()
    buffer = memoryview(raw)
    offset = 0

    header, offset = _read_int32(buffer, offset, 7, "global header", endian)
    magic, version, nspin, nk, nb_write, nb_tot, read_alt = [int(x) for x in header]
    if magic != PAW_OVERLAP_MAGIC:
        raise PawOverlapBackendFormatError(f"Bad PAW overlap magic {magic}; expected {PAW_OVERLAP_MAGIC}.")
    if version != PAW_OVERLAP_VERSION:
        raise PawOverlapBackendFormatError(f"Unsupported PAW overlap version {version}.")
    if nspin < 1 or nk < 1 or nb_write < 1 or nb_tot < nb_write:
        raise PawOverlapBackendFormatError(
            f"Invalid PAW overlap header: nspin={nspin}, nk={nk}, nb_write={nb_write}, nb_tot={nb_tot}."
        )
    if read_alt not in (0, 1):
        raise PawOverlapBackendFormatError(f"Invalid read_alt flag {read_alt}; expected 0 or 1.")

    blocks: list[PawOverlapBlock] = []
    expected_blocks = nspin * nk
    for block_idx in range(expected_blocks):
        block_header, offset = _read_int32(buffer, offset, 3, f"block {block_idx} header", endian)
        spin, k_index, nb = [int(x) for x in block_header]
        if nb != nb_write:
            raise PawOverlapBackendFormatError(
                f"Block {block_idx} has nb={nb}, but header nb_write={nb_write}."
            )
        if not (1 <= spin <= nspin):
            raise PawOverlapBackendFormatError(f"Block {block_idx} has invalid spin={spin}.")
        if not (1 <= k_index <= nk):
            raise PawOverlapBackendFormatError(f"Block {block_idx} has invalid k_index={k_index}.")
        pairs, offset = _read_float64(buffer, offset, 2 * nb * nb, f"block {block_idx} matrix", endian)
        pair_matrix = pairs.reshape((nb * nb, 2))
        values = pair_matrix[:, 0] + 1j * pair_matrix[:, 1]
        matrix = values.reshape((nb, nb), order="F")
        blocks.append(PawOverlapBlock(spin=spin, k_index=k_index, matrix=np.asarray(matrix, dtype=np.complex128)))

    if offset != len(buffer):
        raise PawOverlapBackendFormatError(
            f"Unexpected trailing bytes in {path}: consumed {offset}, file has {len(buffer)} bytes."
        )

    return PawOverlapBinary(
        path=path,
        magic=magic,
        version=version,
        nspin=nspin,
        nk=nk,
        nb_write=nb_write,
        nb_tot=nb_tot,
        read_alternative_wavecar=bool(read_alt),
        blocks=tuple(blocks),
    )


def read_paw_overlap_summary(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    return json.loads(path.read_text())


def validate_paw_overlap_summary(binary: PawOverlapBinary, summary: dict[str, Any]) -> dict[str, Any]:
    records = summary.get("records", [])
    records_are_list = isinstance(records, list)
    read_alt_present = "read_alternative_wavecar_pco" in summary
    checks: dict[str, Any] = {
        "nspin_match": int(summary.get("nspin", -1)) == binary.nspin,
        "nk_match": int(summary.get("nk", -1)) == binary.nk,
        "nb_write_match": int(summary.get("nb_write", -1)) == binary.nb_write,
        "nb_tot_match": int(summary.get("nb_tot", -1)) == binary.nb_tot,
        "read_alternative_key_present": read_alt_present,
        "read_alternative_match": read_alt_present
        and bool(summary.get("read_alternative_wavecar_pco")) == binary.read_alternative_wavecar,
        "records_are_list": records_are_list,
        "record_count_match": records_are_list and len(records) == binary.block_count,
    }
    record_keys = (
        {(int(item.get("spin", -1)), int(item.get("k_index", -1))) for item in records}
        if records_are_list
        else set()
    )
    block_keys = {(block.spin, block.k_index) for block in binary.blocks}
    checks["record_keys_match"] = record_keys == block_keys
    checks["backend_stage"] = summary.get("backend_stage")
    checks["strict_cross_paw_for_different_center_sets"] = bool(
        summary.get("strict_cross_paw_for_different_center_sets", False)
    )
    checks["all_metadata_checks_passed"] = all(
        bool(checks[key])
        for key in (
            "nspin_match",
            "nk_match",
            "nb_write_match",
            "nb_tot_match",
            "read_alternative_key_present",
            "read_alternative_match",
            "records_are_list",
            "record_count_match",
            "record_keys_match",
        )
    )
    return checks


def summarize_identity(
    binary: PawOverlapBinary,
    *,
    diag_tol: float = 1.0e-8,
    offdiag_tol: float = 1.0e-8,
    hermitian_tol: float = 1.0e-8,
) -> dict[str, Any]:
    block_summaries: list[dict[str, Any]] = []
    diag_max = 0.0
    offdiag_max = 0.0
    identity_max = 0.0
    hermitian_max = 0.0
    frobenius_max = 0.0
    singular_min = float("inf")
    singular_max = 0.0
    for block in binary.blocks:
        identity = matrix_delta_from_identity(block.matrix)
        hermitian = hermitian_stats(block.matrix)
        singular_values = np.linalg.svd(block.matrix, compute_uv=False)
        diag_max = max(diag_max, identity["diag_abs_max"])
        offdiag_max = max(offdiag_max, identity["offdiag_abs_max"])
        identity_max = max(identity_max, identity["max_abs"])
        hermitian_max = max(hermitian_max, hermitian["max_abs"])
        frobenius_max = max(frobenius_max, identity["frobenius"])
        singular_min = min(singular_min, float(np.min(singular_values)))
        singular_max = max(singular_max, float(np.max(singular_values)))
        block_summaries.append(
            {
                "spin": int(block.spin),
                "k_index": int(block.k_index),
                "nb": int(block.nb),
                "identity_error": identity,
                "hermiticity": hermitian,
                "singular_values": {
                    "min": float(np.min(singular_values)),
                    "max": float(np.max(singular_values)),
                    "median": float(np.median(singular_values)),
                },
                "hard_gate_passed": bool(
                    identity["diag_abs_max"] <= diag_tol
                    and identity["offdiag_abs_max"] <= offdiag_tol
                    and hermitian["max_abs"] <= hermitian_tol
                ),
            }
        )

    hard_gate_passed = bool(
        diag_max <= diag_tol
        and offdiag_max <= offdiag_tol
        and hermitian_max <= hermitian_tol
    )
    return {
        "check": "same_paw_center_set_identity",
        "hard_gate_passed": hard_gate_passed,
        "hard_gate_thresholds": {
            "diag_tol": float(diag_tol),
            "offdiag_tol": float(offdiag_tol),
            "hermitian_tol": float(hermitian_tol),
        },
        "global": {
            "max_abs_identity_error": float(identity_max),
            "max_abs_diag_error": float(diag_max),
            "max_abs_offdiag": float(offdiag_max),
            "max_abs_hermiticity": float(hermitian_max),
            "max_frobenius_identity_error": float(frobenius_max),
            "min_singular_value": float(singular_min) if binary.blocks else 0.0,
            "max_singular_value": float(singular_max),
        },
        "blocks": block_summaries,
    }
