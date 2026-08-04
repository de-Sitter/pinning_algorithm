from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .paw_cproj_backend_io import (
    CPROJ_SET_ALTERNATIVE_ON_CURRENT_PROJECTORS,
    CPROJ_SET_CURRENT,
    PawCprojBinary,
)
from .paw_overlap_backend_io import PawOverlapBinary, hermitian_stats
from .paw_potcar_radial import PawRadialData
from .vasp_inputs import PoscarData
from .wavecar_stream import StreamingWavecar, align_coefficients_to_common_gvectors


class PawSameCenterReconstructionError(ValueError):
    pass


@dataclass(frozen=True)
class PawQlmMatrix:
    matrix: np.ndarray
    species_blocks: tuple[dict[str, Any], ...]
    atom_blocks: tuple[dict[str, Any], ...]

    @property
    def npro(self) -> int:
        return int(self.matrix.shape[0])

    def summary(self) -> dict[str, Any]:
        return {
            "npro": int(self.npro),
            "shape": [int(x) for x in self.matrix.shape],
            "hermiticity_max_abs": float(np.max(np.abs(self.matrix - self.matrix.T.conjugate())))
            if self.matrix.size
            else 0.0,
            "abs_max": float(np.max(np.abs(self.matrix))) if self.matrix.size else 0.0,
            "finite": bool(np.all(np.isfinite(self.matrix))),
            "species_blocks": list(self.species_blocks),
            "atom_blocks": list(self.atom_blocks),
        }


def contiguous_l_blocks(projector_l: np.ndarray) -> list[tuple[int, int, int]]:
    l_values = np.asarray(projector_l, dtype=int)
    blocks: list[tuple[int, int, int]] = []
    low = 0
    while low < l_values.size:
        l_value = int(l_values[low])
        high = low + 1
        while high < l_values.size and int(l_values[high]) == l_value:
            high += 1
        blocks.append((low, high, l_value))
        low = high
    return blocks


def expand_qion_to_lm(projector_l: np.ndarray, qion: np.ndarray) -> np.ndarray:
    """Expand VASP PAW channel ``QION`` into the CPROJ lm-slot convention.

    VASP's ``SETDIJ_`` fills ``CQIJ`` only inside contiguous blocks with the
    same angular momentum. Within one such block, the channel index runs slow
    and ``m`` runs fast:

    ``slot = lm_base + (channel - block_low) * (2*l + 1) + m``.

    This routine intentionally mirrors that convention instead of grouping
    non-contiguous channels with the same ``l``.
    """

    l_values = np.asarray(projector_l, dtype=int)
    q = np.asarray(qion, dtype=float)
    if l_values.ndim != 1:
        raise PawSameCenterReconstructionError(f"projector_l must be 1D, got shape {l_values.shape}.")
    if np.any(l_values < 0):
        raise PawSameCenterReconstructionError("projector_l contains negative angular momentum values.")
    if q.shape != (l_values.size, l_values.size):
        raise PawSameCenterReconstructionError(
            f"QION shape {q.shape} does not match channel count {l_values.size}."
        )

    nslots = int(sum(2 * int(l_value) + 1 for l_value in l_values))
    q_lm = np.zeros((nslots, nslots), dtype=float)
    lm_base = 0
    for low, high, l_value in contiguous_l_blocks(l_values):
        m_count = 2 * int(l_value) + 1
        for channel_a in range(low, high):
            for channel_b in range(low, high):
                value = float(q[channel_a, channel_b])
                for m_index in range(m_count):
                    row = lm_base + (channel_a - low) * m_count + m_index
                    col = lm_base + (channel_b - low) * m_count + m_index
                    q_lm[row, col] = value
        lm_base += (high - low) * m_count
    return q_lm


def build_q_lm_matrix_from_poscar_radial(poscar: PoscarData, radial: PawRadialData) -> PawQlmMatrix:
    if len(poscar.species) != len(radial.datasets):
        raise PawSameCenterReconstructionError(
            f"POSCAR species count {len(poscar.species)} does not match POTCAR datasets {len(radial.datasets)}."
        )

    species_blocks: list[dict[str, Any]] = []
    atom_blocks: list[dict[str, Any]] = []
    q_blocks: list[np.ndarray] = []
    atom_index = 0
    for species_index, (species, count, dataset) in enumerate(
        zip(poscar.species, poscar.counts, radial.datasets)
    ):
        if species != dataset.species:
            raise PawSameCenterReconstructionError(
                f"POSCAR species {species!r} at index {species_index} does not match POTCAR species "
                f"{dataset.species!r}."
            )
        q_species = expand_qion_to_lm(dataset.projector_l, dataset.qpaw_l0)
        l_blocks = [
            {"low": int(low), "high": int(high), "l": int(l_value)}
            for low, high, l_value in contiguous_l_blocks(dataset.projector_l)
        ]
        species_blocks.append(
            {
                "species_index": int(species_index),
                "species": species,
                "atom_count": int(count),
                "channel_count": int(dataset.channel_count),
                "projector_l": [int(x) for x in dataset.projector_l],
                "contiguous_l_blocks": l_blocks,
                "lm_slots_per_atom": int(q_species.shape[0]),
                "q_lm_hermiticity_max_abs": float(np.max(np.abs(q_species - q_species.T)))
                if q_species.size
                else 0.0,
            }
        )
        for _ in range(int(count)):
            start = int(sum(block.shape[0] for block in q_blocks))
            stop = start + int(q_species.shape[0])
            atom_blocks.append(
                {
                    "atom_index": int(atom_index),
                    "species_index": int(species_index),
                    "species": species,
                    "q_lm_start": int(start),
                    "q_lm_stop": int(stop),
                    "lm_slots": int(q_species.shape[0]),
                }
            )
            q_blocks.append(q_species)
            atom_index += 1

    npro = int(sum(block.shape[0] for block in q_blocks))
    q_full = np.zeros((npro, npro), dtype=float)
    offset = 0
    for block in q_blocks:
        nslot = int(block.shape[0])
        q_full[offset : offset + nslot, offset : offset + nslot] = block
        offset += nslot
    return PawQlmMatrix(
        matrix=q_full,
        species_blocks=tuple(species_blocks),
        atom_blocks=tuple(atom_blocks),
    )


def compute_raw_pseudo_overlap_one_k(
    *,
    bra_wavecar: StreamingWavecar,
    ket_wavecar: StreamingWavecar,
    k_index: int,
    nbands: int,
    coeff_dtype: np.dtype = np.dtype(np.complex128),
) -> tuple[np.ndarray, dict[str, Any]]:
    bra_record = bra_wavecar.read_kpoint_record(k_index)
    ket_record = ket_wavecar.read_kpoint_record(k_index)
    if not np.allclose(bra_record.kpoint, ket_record.kpoint, atol=1.0e-10, rtol=0.0):
        raise PawSameCenterReconstructionError(
            f"k-point mismatch at index {k_index}: {bra_record.kpoint} vs {ket_record.kpoint}."
        )
    if not (1 <= nbands <= bra_wavecar.nb and 1 <= nbands <= ket_wavecar.nb):
        raise PawSameCenterReconstructionError(
            f"nbands={nbands} is outside WAVECAR band ranges bra={bra_wavecar.nb}, ket={ket_wavecar.nb}."
        )
    bands = np.arange(int(nbands), dtype=int)
    bra_coeff = bra_wavecar.read_coefficients(k_index, bands, output_dtype=coeff_dtype)
    ket_coeff = ket_wavecar.read_coefficients(k_index, bands, output_dtype=coeff_dtype)
    bra_common, ket_common, common_g, g_mode = align_coefficients_to_common_gvectors(
        bra_wavecar.gpoints(k_index),
        bra_coeff,
        ket_wavecar.gpoints(k_index),
        ket_coeff,
    )
    overlap = bra_common.conjugate() @ ket_common.T
    return overlap, {
        "k_index": int(k_index + 1),
        "kpoint": [float(x) for x in bra_record.kpoint],
        "bra_nplane": int(bra_record.nplane),
        "ket_nplane": int(ket_record.nplane),
        "common_nplane": int(common_g.shape[0]),
        "gvector_alignment": g_mode,
        "nbands": int(nbands),
    }


def reconstruct_same_center_paw_overlap_block(
    *,
    pseudo_overlap: np.ndarray,
    bra_cproj: np.ndarray,
    ket_cproj: np.ndarray,
    q_lm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(q_lm)
    bra = np.asarray(bra_cproj)
    ket = np.asarray(ket_cproj)
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise PawSameCenterReconstructionError(f"q_lm must be square, got {q.shape}.")
    if bra.shape[0] != q.shape[0] or ket.shape[0] != q.shape[0]:
        raise PawSameCenterReconstructionError(
            f"CPROJ/Q dimension mismatch: bra={bra.shape}, ket={ket.shape}, q={q.shape}."
        )
    if pseudo_overlap.shape != (bra.shape[1], ket.shape[1]):
        raise PawSameCenterReconstructionError(
            f"Pseudo overlap shape {pseudo_overlap.shape} is incompatible with CPROJ "
            f"band dimensions {bra.shape[1]}x{ket.shape[1]}."
        )
    augmentation = bra.conjugate().T @ (q @ ket)
    return np.asarray(pseudo_overlap + augmentation, dtype=np.complex128), np.asarray(augmentation, dtype=np.complex128)


def matrix_difference_stats(reconstructed: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    delta = np.asarray(reconstructed) - np.asarray(reference)
    diag = np.diag(delta)
    offdiag = delta.copy()
    for idx in range(min(offdiag.shape)):
        offdiag[idx, idx] = 0.0
    return {
        "max_abs": float(np.max(np.abs(delta))) if delta.size else 0.0,
        "frobenius": float(np.linalg.norm(delta)),
        "diag_abs_max": float(np.max(np.abs(diag))) if diag.size else 0.0,
        "offdiag_abs_max": float(np.max(np.abs(offdiag))) if offdiag.size else 0.0,
    }


def _diag_real_range(matrix: np.ndarray) -> dict[str, float]:
    diag = np.real(np.diag(matrix))
    if diag.size == 0:
        return {"min": 0.0, "max": 0.0}
    return {"min": float(np.min(diag)), "max": float(np.max(diag))}


def validate_same_center_reconstruction(
    *,
    bra_wavecar: StreamingWavecar,
    ket_wavecar: StreamingWavecar,
    cproj_binary: PawCprojBinary,
    overlap_binary: PawOverlapBinary,
    q_lm: PawQlmMatrix,
    k_indices: list[int],
    bra_set_id: int = CPROJ_SET_CURRENT,
    ket_set_id: int | None = None,
    max_error_tol: float = 2.0e-7,
) -> dict[str, Any]:
    if ket_set_id is None:
        ket_set_id = (
            CPROJ_SET_ALTERNATIVE_ON_CURRENT_PROJECTORS
            if cproj_binary.read_alternative_wavecar
            else CPROJ_SET_CURRENT
        )
    metadata_checks = {
        "cproj_overlap_nspin_match": int(cproj_binary.nspin) == int(overlap_binary.nspin),
        "cproj_overlap_nk_match": int(cproj_binary.nk) == int(overlap_binary.nk),
        "cproj_overlap_nb_write_match": int(cproj_binary.nb_write) == int(overlap_binary.nb_write),
        "cproj_overlap_nb_tot_match": int(cproj_binary.nb_tot) == int(overlap_binary.nb_tot),
        "cproj_overlap_read_alt_match": bool(cproj_binary.read_alternative_wavecar)
        == bool(overlap_binary.read_alternative_wavecar),
        "q_lm_npro_match": int(q_lm.npro) == int(cproj_binary.npro),
        "wavecar_bra_nb_sufficient": int(bra_wavecar.nb) >= int(cproj_binary.nb_write),
        "wavecar_ket_nb_sufficient": int(ket_wavecar.nb) >= int(cproj_binary.nb_write),
        "wavecar_bra_nk_match": int(bra_wavecar.nk) == int(cproj_binary.nk),
        "wavecar_ket_nk_match": int(ket_wavecar.nk) == int(cproj_binary.nk),
    }
    metadata_checks["all_metadata_checks_passed"] = all(bool(value) for value in metadata_checks.values())
    if not metadata_checks["all_metadata_checks_passed"]:
        return {
            "check": "same_center_paw_overlap_reconstruction_from_cproj_qion",
            "hard_gate_passed": False,
            "hard_gate_reason": "Metadata checks failed before numerical reconstruction.",
            "metadata_checks": metadata_checks,
            "q_lm_summary": q_lm.summary(),
            "blocks": [],
        }

    block_summaries: list[dict[str, Any]] = []
    max_abs = 0.0
    max_diag = 0.0
    max_offdiag = 0.0
    max_frobenius = 0.0
    max_recon_herm = 0.0
    all_finite = True
    for k_index in k_indices:
        pseudo, pseudo_summary = compute_raw_pseudo_overlap_one_k(
            bra_wavecar=bra_wavecar,
            ket_wavecar=ket_wavecar,
            k_index=int(k_index),
            nbands=int(cproj_binary.nb_write),
        )
        bra_cproj = cproj_binary.block_by_spin_k_set(1, int(k_index) + 1, int(bra_set_id)).matrix
        ket_cproj = cproj_binary.block_by_spin_k_set(1, int(k_index) + 1, int(ket_set_id)).matrix
        reconstructed, augmentation = reconstruct_same_center_paw_overlap_block(
            pseudo_overlap=pseudo,
            bra_cproj=bra_cproj,
            ket_cproj=ket_cproj,
            q_lm=q_lm.matrix,
        )
        reference = overlap_binary.block_by_spin_k(1, int(k_index) + 1).matrix
        err = matrix_difference_stats(reconstructed, reference)
        recon_herm = hermitian_stats(reconstructed) if reconstructed.shape[0] == reconstructed.shape[1] else None
        max_abs = max(max_abs, err["max_abs"])
        max_diag = max(max_diag, err["diag_abs_max"])
        max_offdiag = max(max_offdiag, err["offdiag_abs_max"])
        max_frobenius = max(max_frobenius, err["frobenius"])
        if recon_herm is not None:
            max_recon_herm = max(max_recon_herm, recon_herm["max_abs"])
        block_finite = bool(
            np.all(np.isfinite(pseudo))
            and np.all(np.isfinite(augmentation))
            and np.all(np.isfinite(reconstructed))
        )
        all_finite = all_finite and block_finite
        block_summaries.append(
            {
                "spin": 1,
                "k_index": int(k_index + 1),
                "bra_set_id": int(bra_set_id),
                "ket_set_id": int(ket_set_id),
                "pseudo": {
                    **pseudo_summary,
                    "diag_real_range": _diag_real_range(pseudo),
                    "abs_max": float(np.max(np.abs(pseudo))) if pseudo.size else 0.0,
                },
                "augmentation": {
                    "diag_real_range": _diag_real_range(augmentation),
                    "abs_max": float(np.max(np.abs(augmentation))) if augmentation.size else 0.0,
                },
                "reconstructed_hermiticity": recon_herm,
                "difference_from_backend": err,
                "finite": bool(block_finite),
                "hard_gate_passed": bool(block_finite and err["max_abs"] <= float(max_error_tol)),
            }
        )

    hard_gate = bool(all_finite and max_abs <= float(max_error_tol))
    return {
        "check": "same_center_paw_overlap_reconstruction_from_cproj_qion",
        "hard_gate_passed": bool(hard_gate),
        "hard_gate_reason": "passed"
        if hard_gate
        else f"Require finite reconstructed blocks and max_abs_error <= {max_error_tol:g}.",
        "hard_gate_thresholds": {"max_error_tol": float(max_error_tol)},
        "metadata_checks": metadata_checks,
        "q_lm_summary": q_lm.summary(),
        "global": {
            "max_abs_error": float(max_abs),
            "max_abs_diag_error": float(max_diag),
            "max_abs_offdiag_error": float(max_offdiag),
            "max_frobenius_error": float(max_frobenius),
            "max_reconstructed_hermiticity": float(max_recon_herm),
            "all_blocks_finite": bool(all_finite),
        },
        "blocks": block_summaries,
    }
