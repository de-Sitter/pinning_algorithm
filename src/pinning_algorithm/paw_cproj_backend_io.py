from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any

import numpy as np


PAW_CPROJ_MAGIC = 20260430
PAW_CPROJ_VERSION = 1
AUTHOR_CPROJ_MAGIC = b"PINCPR01"
AUTHOR_CPROJ_HEADER_I4_COUNT = 16
AUTHOR_CPROJ_ENDIAN_MARK = 16909060

CPROJ_SET_CURRENT = 1
CPROJ_SET_ALTERNATIVE_ON_CURRENT_PROJECTORS = 2


class PawCprojBackendFormatError(ValueError):
    pass


@dataclass(frozen=True)
class PawCprojBlock:
    spin: int
    k_index: int
    set_id: int
    matrix: np.ndarray

    @property
    def npro(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def nb(self) -> int:
        return int(self.matrix.shape[1])


@dataclass(frozen=True)
class PawCprojBinary:
    path: Path
    magic: int | str
    version: int
    nspin: int
    nk: int
    nb_write: int
    nb_tot: int
    npro: int
    npro_tot: int
    read_alternative_wavecar: bool
    nsets: int
    blocks: tuple[PawCprojBlock, ...]
    format_name: str = "paw_overlap_backend_block_v1"
    storage_npro: int | None = None

    @property
    def block_count(self) -> int:
        return len(self.blocks)

    def block_by_spin_k_set(self, spin: int, k_index: int, set_id: int) -> PawCprojBlock:
        for block in self.blocks:
            if block.spin == spin and block.k_index == k_index and block.set_id == set_id:
                return block
        raise KeyError(f"No CPROJ block for spin={spin}, k_index={k_index}, set_id={set_id}.")


def _read_exact(buffer: memoryview, offset: int, nbytes: int, label: str) -> tuple[memoryview, int]:
    end = offset + nbytes
    if end > len(buffer):
        raise PawCprojBackendFormatError(
            f"Truncated PIN_PAW_CPROJ binary while reading {label}: "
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


def _read_author_cproj_binary(path: Path) -> PawCprojBinary:
    """Read a fixed-header ``PINCPR01`` author export.

    The stored projector axis can include zero MPI padding after the physical
    ``nproj_tot`` channels. Returned blocks expose only physical projectors in
    the same ``(projector, band)`` convention as the backend block format.
    """

    header_bytes = 8 + 4 * AUTHOR_CPROJ_HEADER_I4_COUNT
    with path.open("rb") as handle:
        raw_header = handle.read(header_bytes)
    if len(raw_header) != header_bytes or raw_header[:8] != AUTHOR_CPROJ_MAGIC:
        raise PawCprojBackendFormatError(f"{path} has a truncated or invalid PINCPR01 header.")
    values = struct.unpack("<16i", raw_header[8:])
    endian = "<"
    if values[-1] != AUTHOR_CPROJ_ENDIAN_MARK:
        values = struct.unpack(">16i", raw_header[8:])
        endian = ">"
    if values[-1] != AUTHOR_CPROJ_ENDIAN_MARK:
        raise PawCprojBackendFormatError(f"{path} has an invalid PINCPR01 endian marker.")
    (
        version,
        header_count,
        record_kind,
        set_id,
        nspin,
        nk,
        nband,
        storage_npro,
        physical_npro,
        nspinors,
        nb_tot,
        _nb_parallel,
        _gamma_real,
        complex128_storage,
        current_centers_only,
        _endian_mark,
    ) = (int(value) for value in values)
    if version != 1 or header_count != AUTHOR_CPROJ_HEADER_I4_COUNT:
        raise PawCprojBackendFormatError(
            f"{path} has unsupported PINCPR01 version/header {version}/{header_count}."
        )
    if record_kind != 1 or set_id != CPROJ_SET_CURRENT:
        raise PawCprojBackendFormatError(
            f"{path} is not current-center CPROJ set 1: kind={record_kind}, set={set_id}."
        )
    if nspin < 1 or nk < 1 or nband < 1 or physical_npro < 1:
        raise PawCprojBackendFormatError(
            f"{path} has invalid dimensions {nspin}/{nk}/{nband}/{physical_npro}."
        )
    if storage_npro < physical_npro:
        raise PawCprojBackendFormatError(
            f"{path} stores {storage_npro} projectors but declares {physical_npro} physical."
        )
    if nspinors != 1 or complex128_storage != 1 or current_centers_only != 1:
        raise PawCprojBackendFormatError(
            f"{path} has unsupported flags: nspinors={nspinors}, "
            f"complex128={complex128_storage}, current_centers_only={current_centers_only}."
        )

    expected_size = header_bytes + nspin * nk * nband * storage_npro * 2 * 8
    if path.stat().st_size != expected_size:
        raise PawCprojBackendFormatError(
            f"{path} size is {path.stat().st_size}, expected {expected_size}."
        )
    storage = np.memmap(
        path,
        dtype=np.dtype(endian + "f8"),
        mode="r",
        offset=header_bytes,
        shape=(nspin, nk, nband, storage_npro, 2),
        order="C",
    )
    if not np.all(np.isfinite(storage)):
        raise PawCprojBackendFormatError(f"{path} contains non-finite PINCPR01 values.")
    if storage_npro > physical_npro and np.any(storage[..., physical_npro:, :] != 0.0):
        raise PawCprojBackendFormatError(
            f"{path} has nonzero MPI projector padding after channel {physical_npro}."
        )

    blocks: list[PawCprojBlock] = []
    for spin in range(nspin):
        for k_index in range(nk):
            stored_block = storage[spin, k_index, :, :physical_npro, :]
            band_projector = stored_block[..., 0] + 1.0j * stored_block[..., 1]
            blocks.append(
                PawCprojBlock(
                    spin=spin + 1,
                    k_index=k_index + 1,
                    set_id=CPROJ_SET_CURRENT,
                    matrix=np.asarray(band_projector.T, dtype=np.complex128),
                )
            )
    del storage
    return PawCprojBinary(
        path=path,
        magic=AUTHOR_CPROJ_MAGIC.decode("ascii"),
        version=version,
        nspin=nspin,
        nk=nk,
        nb_write=nband,
        nb_tot=nb_tot,
        npro=physical_npro,
        npro_tot=physical_npro,
        read_alternative_wavecar=False,
        nsets=1,
        blocks=tuple(blocks),
        format_name="vasp_author_pincpr01_v1",
        storage_npro=storage_npro,
    )


def read_paw_cproj_binary(path: str | Path, *, endian: str = "<") -> PawCprojBinary:
    """Read ``PIN_PAW_CPROJ.bin`` written by the VASP PAW overlap hook.

    The binary stores projector coefficients exactly as VASP computed them for
    the current PAW center set. If ``read_alternative_wavecar`` is true, set 2
    contains the alternative WAVECAR projected onto the current run's PAW
    centers; it is not a separate defect/clean center set by itself.
    """

    path = Path(path)
    with path.open("rb") as handle:
        prefix = handle.read(8)
    if prefix == AUTHOR_CPROJ_MAGIC:
        return _read_author_cproj_binary(path)
    raw = path.read_bytes()
    buffer = memoryview(raw)
    offset = 0

    header, offset = _read_int32(buffer, offset, 10, "global header", endian)
    magic, version, nspin, nk, nb_write, nb_tot, npro, npro_tot, read_alt, nsets = [int(x) for x in header]
    if magic != PAW_CPROJ_MAGIC:
        raise PawCprojBackendFormatError(f"Bad CPROJ magic {magic}; expected {PAW_CPROJ_MAGIC}.")
    if version != PAW_CPROJ_VERSION:
        raise PawCprojBackendFormatError(f"Unsupported CPROJ version {version}.")
    if nspin < 1 or nk < 1 or nb_write < 1 or nb_tot < nb_write or npro < 1 or npro_tot < npro:
        raise PawCprojBackendFormatError(
            "Invalid CPROJ header: "
            f"nspin={nspin}, nk={nk}, nb_write={nb_write}, nb_tot={nb_tot}, npro={npro}, npro_tot={npro_tot}."
        )
    if read_alt not in (0, 1):
        raise PawCprojBackendFormatError(f"Invalid read_alt flag {read_alt}; expected 0 or 1.")
    if nsets not in (1, 2):
        raise PawCprojBackendFormatError(f"Invalid nsets={nsets}; expected 1 or 2.")
    if bool(read_alt) != (nsets == 2):
        raise PawCprojBackendFormatError(f"Inconsistent read_alt={read_alt} and nsets={nsets}.")

    blocks: list[PawCprojBlock] = []
    expected_blocks = nspin * nk * nsets
    for block_idx in range(expected_blocks):
        block_header, offset = _read_int32(buffer, offset, 5, f"block {block_idx} header", endian)
        spin, k_index, set_id, block_npro, block_nb = [int(x) for x in block_header]
        if not (1 <= spin <= nspin):
            raise PawCprojBackendFormatError(f"Block {block_idx} has invalid spin={spin}.")
        if not (1 <= k_index <= nk):
            raise PawCprojBackendFormatError(f"Block {block_idx} has invalid k_index={k_index}.")
        if not (1 <= set_id <= nsets):
            raise PawCprojBackendFormatError(f"Block {block_idx} has invalid set_id={set_id}.")
        if block_npro != npro or block_nb != nb_write:
            raise PawCprojBackendFormatError(
                f"Block {block_idx} shape mismatch: npro={block_npro}, nb={block_nb}; "
                f"header npro={npro}, nb_write={nb_write}."
            )
        pairs, offset = _read_float64(buffer, offset, 2 * npro * nb_write, f"block {block_idx} matrix", endian)
        pair_matrix = pairs.reshape((npro * nb_write, 2))
        values = pair_matrix[:, 0] + 1j * pair_matrix[:, 1]
        matrix = values.reshape((npro, nb_write), order="F")
        blocks.append(
            PawCprojBlock(
                spin=spin,
                k_index=k_index,
                set_id=set_id,
                matrix=np.asarray(matrix, dtype=np.complex128),
            )
        )

    if offset != len(buffer):
        raise PawCprojBackendFormatError(
            f"Unexpected trailing bytes in {path}: consumed {offset}, file has {len(buffer)} bytes."
        )

    return PawCprojBinary(
        path=path,
        magic=magic,
        version=version,
        nspin=nspin,
        nk=nk,
        nb_write=nb_write,
        nb_tot=nb_tot,
        npro=npro,
        npro_tot=npro_tot,
        read_alternative_wavecar=bool(read_alt),
        nsets=nsets,
        blocks=tuple(blocks),
        format_name="paw_overlap_backend_block_v1",
        storage_npro=npro,
    )


def validate_paw_cproj_summary(binary: PawCprojBinary, summary: dict[str, Any]) -> dict[str, Any]:
    write_cproj_present = "write_cproj" in summary
    checks: dict[str, Any] = {
        "nspin_match": int(summary.get("nspin", -1)) == binary.nspin,
        "nk_match": int(summary.get("nk", -1)) == binary.nk,
        "nb_write_match": int(summary.get("nb_write", -1)) == binary.nb_write,
        "nb_tot_match": int(summary.get("nb_tot", -1)) == binary.nb_tot,
        "npro_match": int(summary.get("npro", -1)) == binary.npro,
        "npro_tot_match": int(summary.get("npro_tot", -1)) == binary.npro_tot,
        "write_cproj_key_present": write_cproj_present,
        "write_cproj_true": write_cproj_present and bool(summary.get("write_cproj")) is True,
        "read_alternative_match": bool(summary.get("read_alternative_wavecar_pco", False))
        == binary.read_alternative_wavecar,
    }
    checks["all_metadata_checks_passed"] = all(bool(value) for value in checks.values())
    return checks


def summarize_paw_cproj(binary: PawCprojBinary) -> dict[str, Any]:
    block_summaries = []
    global_norm_min = float("inf")
    global_norm_max = 0.0
    for block in binary.blocks:
        column_norms = np.sqrt(np.sum(np.abs(block.matrix) ** 2, axis=0))
        global_norm_min = min(global_norm_min, float(np.min(column_norms)))
        global_norm_max = max(global_norm_max, float(np.max(column_norms)))
        block_summaries.append(
            {
                "spin": int(block.spin),
                "k_index": int(block.k_index),
                "set_id": int(block.set_id),
                "shape": [int(block.npro), int(block.nb)],
                "column_norm_min": float(np.min(column_norms)),
                "column_norm_median": float(np.median(column_norms)),
                "column_norm_max": float(np.max(column_norms)),
                "abs_max": float(np.max(np.abs(block.matrix))) if block.matrix.size else 0.0,
                "finite": bool(np.all(np.isfinite(block.matrix))),
            }
        )
    return {
        "format_name": binary.format_name,
        "magic": binary.magic,
        "storage_npro": int(binary.storage_npro or binary.npro),
        "block_count": int(binary.block_count),
        "global_column_norm_min": 0.0 if global_norm_min == float("inf") else float(global_norm_min),
        "global_column_norm_max": float(global_norm_max),
        "all_blocks_finite": all(bool(item["finite"]) for item in block_summaries),
        "blocks": block_summaries,
    }
