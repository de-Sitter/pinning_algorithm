#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Iterable

import numpy as np


from .paw_cproj_backend_io import CPROJ_SET_CURRENT, read_paw_cproj_binary
from .paw_pairing import (
    build_species_operator_quadrature,
    bvk_phase_matrix,
    bvk_phase_unitarity_error,
    centered_bvk_translations,
    compute_bvk_paw_augmentations,
)
from .paw_potcar_radial import read_paw_radial_data
from .paw_same_center_reconstruction import (
    build_q_lm_matrix_from_poscar_radial,
    expand_qion_to_lm,
)
from .unk_delta import (
    UnkReader,
    _write_npz_atomic,
    load_profiles,
    raw_grid_fractional_coordinates,
    read_wannier_checkpoint,
)
from .vasp_inputs import read_poscar


def _fingerprint(path: Path) -> dict[str, object]:
    resolved = path.resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _small_file_sha256(path: Path, limit_bytes: int = 64 * 1024 * 1024) -> str | None:
    if path.stat().st_size > limit_bytes:
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _matrix_stats(matrix: np.ndarray) -> dict[str, object]:
    values = np.asarray(matrix)
    return {
        "shape": [int(value) for value in values.shape],
        "max_abs": float(np.max(np.abs(values))) if values.size else 0.0,
        "frobenius": float(np.linalg.norm(values)),
        "finite": bool(np.all(np.isfinite(values))),
    }


def _symmetry_error(matrix: np.ndarray) -> float:
    return float(np.max(np.abs(matrix - matrix.T))) if matrix.size else 0.0


def _hermiticity_error(matrix: np.ndarray) -> float:
    return float(np.max(np.abs(matrix - matrix.conjugate().T))) if matrix.size else 0.0


def _quadrature_constant_errors(radial, quadratures) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for dataset, quadrature in zip(radial.datasets, quadratures):
        actual = quadrature.operator_matrix(np.ones(quadrature.npoints, dtype=np.complex128))
        expected = expand_qion_to_lm(dataset.projector_l, dataset.qpaw_l0)
        delta = actual - expected
        summaries.append(
            {
                **quadrature.summary(),
                "constant_operator_qion_max_abs_error": float(np.max(np.abs(delta))),
                "constant_operator_qion_relative_frobenius_error": float(
                    np.linalg.norm(delta) / max(np.linalg.norm(expected), np.finfo(float).tiny)
                ),
            }
        )
    return summaries


def raw_band_indices(
    compact_indices: np.ndarray,
    *,
    raw_band_offset: int,
    raw_band_count: int,
) -> np.ndarray:
    """Map zero-based checkpoint band indices onto the raw VASP band axis."""
    offset = int(raw_band_offset)
    count = int(raw_band_count)
    compact = np.asarray(compact_indices, dtype=np.int64)
    if offset < 0:
        raise ValueError(f"raw-band-offset must be non-negative, got {offset}.")
    if count <= 0:
        raise ValueError(f"raw band count must be positive, got {count}.")
    if compact.ndim != 1 or np.any(compact < 0):
        raise ValueError("Checkpoint band indices must be a non-negative one-dimensional array.")
    mapped = compact + offset
    if mapped.size and int(mapped[-1] if np.all(mapped[:-1] <= mapped[1:]) else np.max(mapped)) >= count:
        raise ValueError(
            "Mapped checkpoint band index exceeds the raw VASP band axis: "
            f"max compact={int(np.max(compact))}, offset={offset}, raw bands={count}."
        )
    return mapped


def apply_home_cell_shifts(
    combined_coefficients: np.ndarray,
    *,
    kpoint_lattice: np.ndarray,
    home_shifts: np.ndarray,
) -> np.ndarray:
    """Translate each Wannier orbital to its selected home-cell representative."""
    combined = np.asarray(combined_coefficients, dtype=np.complex128)
    shifts = np.asarray(home_shifts, dtype=np.int64)
    kpoint = np.asarray(kpoint_lattice, dtype=float)
    if combined.ndim != 2:
        raise ValueError(f"Combined coefficients must be two-dimensional, got {combined.shape}.")
    if shifts.shape != (combined.shape[1], 3):
        raise ValueError(
            f"Home shifts shape {shifts.shape} does not match {(combined.shape[1], 3)}."
        )
    if kpoint.shape != (3,):
        raise ValueError(f"k point must have shape (3,), got {kpoint.shape}.")
    phase = np.exp(-2.0j * np.pi * (shifts @ kpoint))
    return combined * phase[None, :]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute one Born-von-Karman translation shard of a PAW-complete "
            "Wannier pairing matrix from same-gauge UNK and CPROJ data."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--unk-dir", type=Path, required=True)
    parser.add_argument("--cproj", type=Path, required=True)
    parser.add_argument("--poscar", type=Path, required=True)
    parser.add_argument("--potcar", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument(
        "--basis-id",
        required=True,
        help="Stable identifier for the localized checkpoint/home-cell basis.",
    )
    parser.add_argument("--translation-index", type=int, required=True)
    parser.add_argument(
        "--raw-band-offset",
        type=int,
        default=0,
        help=(
            "Zero-based offset from checkpoint compact bands to the raw VASP UNK/CPROJ "
            "band axis. For example, 72 maps compact band 0 to raw one-based band 73."
        ),
    )
    parser.add_argument(
        "--home-shifts",
        type=Path,
        help=(
            "Optional Nwann x 3 integer .npy array defining centre_translated = "
            "centre_checkpoint + shift @ cell. The corresponding Wannier gauge is "
            "U_translated(k)=U_checkpoint(k) diag(exp(-2*pi*i*k.shift))."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-points", type=int, default=65536)
    parser.add_argument("--matrix-workers", type=int, default=2)
    parser.add_argument("--n-mu", type=int, default=8)
    parser.add_argument("--n-phi", type=int, default=16)
    parser.add_argument("--progress-every", type=int, default=8)
    parser.add_argument("--max-smooth-overlap-abs", type=float, default=10.0)
    parser.add_argument("--max-smooth-pairing-abs-ev", type=float, default=1.0)
    parser.add_argument("--stop-after-augmentation", action="store_true")
    args = parser.parse_args()

    if not str(args.basis_id).strip():
        raise ValueError("basis-id must be non-empty.")
    if (
        args.chunk_points <= 0
        or args.matrix_workers <= 0
        or args.raw_band_offset < 0
        or args.max_smooth_overlap_abs <= 0.0
        or args.max_smooth_pairing_abs_ev <= 0.0
    ):
        raise ValueError("Chunk, worker, and amplitude-gate values must be positive.")

    started = time.perf_counter()
    checkpoint = read_wannier_checkpoint(args.checkpoint)
    if args.home_shifts is None:
        home_shifts = np.zeros((checkpoint.num_wannier, 3), dtype=np.int64)
        home_shift_input = None
    else:
        loaded_shifts = np.load(args.home_shifts, allow_pickle=False)
        if not np.issubdtype(loaded_shifts.dtype, np.integer):
            if not np.allclose(loaded_shifts, np.rint(loaded_shifts), rtol=0.0, atol=0.0):
                raise ValueError(f"{args.home_shifts}: home shifts must be exact integers.")
        home_shifts = np.asarray(np.rint(loaded_shifts), dtype=np.int64)
        if home_shifts.shape != (checkpoint.num_wannier, 3):
            raise ValueError(
                f"{args.home_shifts}: home shifts shape {home_shifts.shape} does not match "
                f"{(checkpoint.num_wannier, 3)}."
            )
        home_shift_input = {
            **_fingerprint(args.home_shifts),
            "sha256": _small_file_sha256(args.home_shifts),
        }
    translations = centered_bvk_translations(checkpoint.mp_grid)
    translation_index = int(args.translation_index)
    if not 0 <= translation_index < translations.shape[0]:
        raise ValueError(
            f"translation-index must be in 0..{translations.shape[0] - 1}, got {translation_index}."
        )
    translation = translations[translation_index]
    phase = bvk_phase_matrix(checkpoint.kpoints_lattice, translations)
    phase_error = bvk_phase_unitarity_error(checkpoint.kpoints_lattice, translations)
    if phase_error > 1.0e-10:
        raise RuntimeError(f"BvK phase basis is not unitary: max error {phase_error:.6e}.")

    profiles, profile_hash = load_profiles(args.profiles)
    selected_wannier = np.arange(checkpoint.num_wannier, dtype=np.int64)
    included_by_k: list[np.ndarray] = []
    combined_by_k: list[np.ndarray] = []
    for k_index in range(checkpoint.num_kpoints):
        included, combined = checkpoint.combined_coefficients(k_index, selected_wannier)
        included_by_k.append(included)
        combined_by_k.append(
            apply_home_cell_shifts(
                combined,
                kpoint_lattice=checkpoint.kpoints_lattice[:, k_index],
                home_shifts=home_shifts,
            )
        )

    cproj = read_paw_cproj_binary(args.cproj)
    if cproj.nspin != 1 or cproj.nk != checkpoint.num_kpoints:
        raise ValueError(
            f"CPROJ spin/k mismatch: nspin={cproj.nspin}, nk={cproj.nk}, "
            f"checkpoint nk={checkpoint.num_kpoints}."
        )
    if cproj.nb_write < checkpoint.num_bands:
        raise ValueError(f"CPROJ has only {cproj.nb_write} raw bands.")
    if cproj.nsets not in (1, 2):
        raise ValueError(f"Unsupported CPROJ set count {cproj.nsets}.")

    raw_included_by_k = [
        raw_band_indices(
            included,
            raw_band_offset=int(args.raw_band_offset),
            raw_band_count=int(cproj.nb_write),
        )
        for included in included_by_k
    ]

    projector_wannier = np.zeros((cproj.npro, checkpoint.num_wannier), dtype=np.complex128)
    for k_index in range(checkpoint.num_kpoints):
        block = cproj.block_by_spin_k_set(1, k_index + 1, CPROJ_SET_CURRENT).matrix
        projected = block[:, raw_included_by_k[k_index]] @ combined_by_k[k_index]
        projector_wannier += phase[translation_index, k_index] * projected / float(checkpoint.num_kpoints)
    cproj_metadata = {
        "format_name": str(cproj.format_name),
        "magic": cproj.magic,
        "nspin": int(cproj.nspin),
        "nk": int(cproj.nk),
        "nb_write": int(cproj.nb_write),
        "npro": int(cproj.npro),
        "storage_npro": int(cproj.storage_npro or cproj.npro),
        "nsets": int(cproj.nsets),
        "raw_band_offset_zero_based": int(args.raw_band_offset),
        "checkpoint_compact_band_range_zero_based": [0, int(checkpoint.num_bands - 1)],
        "raw_checkpoint_band_range_one_based": [
            int(args.raw_band_offset + 1),
            int(args.raw_band_offset + checkpoint.num_bands),
        ],
    }
    del cproj

    poscar = read_poscar(args.poscar)
    radial = read_paw_radial_data(args.potcar)
    q_lm = build_q_lm_matrix_from_poscar_radial(poscar, radial)
    if q_lm.npro != projector_wannier.shape[0]:
        raise ValueError(
            f"POTCAR/POSCAR projector count {q_lm.npro} differs from CPROJ {projector_wannier.shape[0]}."
        )
    quadratures = tuple(
        build_species_operator_quadrature(dataset, n_mu=args.n_mu, n_phi=args.n_phi)
        for dataset in radial.datasets
    )
    quadrature_checks = _quadrature_constant_errors(radial, quadratures)
    max_qion_error = max(float(item["constant_operator_qion_max_abs_error"]) for item in quadrature_checks)
    if max_qion_error > 2.0e-6:
        raise RuntimeError(f"PAW constant-operator radial/angular quadrature failed: {max_qion_error:.6e}.")

    fields = tuple((lambda coordinates, profile=profile: profile.evaluate(coordinates)) for profile in profiles)
    augmentation_started = time.perf_counter()
    augmentation = compute_bvk_paw_augmentations(
        projectors_bvk=projector_wannier[None, :, :],
        translations=translation[None, :],
        lattice_angstrom=checkpoint.real_lattice_angstrom,
        atom_positions_direct=poscar.positions_direct,
        atom_blocks=q_lm.atom_blocks,
        q_lm=q_lm.matrix,
        species_quadratures=quadratures,
        fields=fields,
    )
    augmentation_elapsed = time.perf_counter() - augmentation_started
    if args.stop_after_augmentation:
        summary = {
            "kind": "paw_complete_augmentation_benchmark_v1",
            "basis_id": str(args.basis_id),
            "translation_index": int(translation_index),
            "translation_lattice": [int(value) for value in translation],
            "num_wannier": int(checkpoint.num_wannier),
            "num_paw_projectors": int(projector_wannier.shape[0]),
            "profiles": [asdict(profile) for profile in profiles],
            "profile_hash": profile_hash,
            "bvk_phase_unitarity_max_abs": float(phase_error),
            "cproj_metadata": cproj_metadata,
            "quadrature_checks": quadrature_checks,
            "augmentation_elapsed_s": float(augmentation_elapsed),
            "norm_augmentation": {
                **_matrix_stats(augmentation.norm_augmentation),
                "hermiticity_max_abs": _hermiticity_error(augmentation.norm_augmentation),
            },
            "pairing": [
                {
                    "profile": profile.name,
                    **_matrix_stats(augmentation.pairing_augmentation[index]),
                    "symmetry_max_abs_ev": _symmetry_error(augmentation.pairing_augmentation[index]),
                }
                for index, profile in enumerate(profiles)
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_npz_atomic(
            args.output,
            metadata_json=np.asarray(json.dumps(summary, sort_keys=True)),
            norm_augmentation=augmentation.norm_augmentation,
            pairing_augmentation=augmentation.pairing_augmentation,
        )
        print(json.dumps(summary, indent=2), flush=True)
        return

    first_unk = args.unk_dir / "UNK00001.1"
    with UnkReader(first_unk, io_backend="pread") as reader:
        dimensions = reader.header.dimensions
    total_grid = int(np.prod(np.asarray(dimensions, dtype=np.int64)))
    fractions = raw_grid_fractional_coordinates(np.arange(total_grid, dtype=np.int64), dimensions)
    wannier = np.zeros((total_grid, checkpoint.num_wannier), dtype=np.complex128)
    timing = {
        "augmentation_s": float(augmentation_elapsed),
        "sequential_unk_read_s": 0.0,
        "wannier_contraction_s": 0.0,
        "matrix_accumulation_s": 0.0,
    }
    bytes_read = 0
    unk_inputs: list[dict[str, object]] = []

    k_order = np.roll(np.arange(checkpoint.num_kpoints, dtype=np.int64), -translation_index)
    for sequence, k_raw in enumerate(k_order, start=1):
        k_index = int(k_raw)
        unk_path = args.unk_dir / f"UNK{k_index + 1:05d}.1"
        with UnkReader(unk_path, io_backend="pread") as reader:
            if reader.header.dimensions != dimensions or reader.header.kpoint_index != k_index + 1:
                raise ValueError(f"{unk_path}: inconsistent UNK grid or k-point index.")
            raw_indices = raw_band_indices(
                included_by_k[k_index],
                raw_band_offset=int(args.raw_band_offset),
                raw_band_count=int(reader.header.num_bands),
            )
            read_started = time.perf_counter()
            periodic = reader.read_block(raw_indices, 0, total_grid)
            timing["sequential_unk_read_s"] += time.perf_counter() - read_started
            bytes_read += int(reader.bytes_read)
        unk_inputs.append(_fingerprint(unk_path))

        contraction_started = time.perf_counter()
        contribution = periodic @ combined_by_k[k_index]
        del periodic
        realspace_phase = np.exp(
            2.0j * np.pi * (fractions @ checkpoint.kpoints_lattice[:, k_index])
        )
        contribution *= (
            realspace_phase * phase[translation_index, k_index] / float(checkpoint.num_kpoints)
        )[:, None]
        del realspace_phase
        wannier += contribution
        del contribution
        timing["wannier_contraction_s"] += time.perf_counter() - contraction_started
        print(
            f"[translation {translation_index}] k-point {sequence}/{checkpoint.num_kpoints} "
            f"(checkpoint index {k_index + 1})",
            flush=True,
        )

    del fractions
    smooth_overlap = np.zeros((checkpoint.num_wannier, checkpoint.num_wannier), dtype=np.complex128)
    smooth_pairing = np.zeros(
        (len(profiles), checkpoint.num_wannier, checkpoint.num_wannier), dtype=np.complex128
    )
    weight = 1.0 / float(total_grid)
    translation_cart = translation @ checkpoint.real_lattice_angstrom
    chunks = list(range(0, total_grid, int(args.chunk_points)))
    executor = ThreadPoolExecutor(max_workers=args.matrix_workers) if args.matrix_workers > 1 else None
    try:
        for chunk_number, start in enumerate(chunks, start=1):
            stop = min(total_grid, start + int(args.chunk_points))
            accumulation_started = time.perf_counter()
            block = wannier[start:stop]
            block_conjugate = block.conjugate()
            indices = np.arange(start, stop, dtype=np.int64)
            coordinates = (
                raw_grid_fractional_coordinates(indices, dimensions)
                @ checkpoint.real_lattice_angstrom
                + translation_cart[None, :]
            )
            tasks = [("overlap", -1)] + [("profile", index) for index in range(len(profiles))]

            def contribution_for(task: tuple[str, int]) -> tuple[str, int, np.ndarray]:
                kind, profile_index = task
                if kind == "overlap":
                    matrix = block_conjugate.T @ block
                else:
                    values = profiles[profile_index].evaluate(coordinates)
                    matrix = block_conjugate.T @ (values[:, None] * block_conjugate)
                return kind, profile_index, weight * matrix

            contributions: Iterable[tuple[str, int, np.ndarray]]
            contributions = map(contribution_for, tasks) if executor is None else executor.map(contribution_for, tasks)
            for kind, profile_index, matrix in contributions:
                if kind == "overlap":
                    smooth_overlap += matrix
                else:
                    smooth_pairing[profile_index] += matrix
            timing["matrix_accumulation_s"] += time.perf_counter() - accumulation_started
            if args.progress_every > 0 and (
                chunk_number % int(args.progress_every) == 0 or chunk_number == len(chunks)
            ):
                print(
                    f"[translation {translation_index}] matrix chunk {chunk_number}/{len(chunks)}",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    smooth_overlap = 0.5 * (smooth_overlap + smooth_overlap.conjugate().T)
    smooth_pairing = 0.5 * (smooth_pairing + smooth_pairing.transpose(0, 2, 1))
    norm_augmentation = augmentation.norm_augmentation
    pairing_augmentation = augmentation.pairing_augmentation
    total_overlap = smooth_overlap + norm_augmentation
    total_pairing = smooth_pairing + pairing_augmentation
    total_overlap = 0.5 * (total_overlap + total_overlap.conjugate().T)
    total_pairing = 0.5 * (total_pairing + total_pairing.transpose(0, 2, 1))
    smooth_overlap_max_abs = float(np.max(np.abs(smooth_overlap)))
    smooth_pairing_max_abs_ev = float(np.max(np.abs(smooth_pairing)))
    if smooth_overlap_max_abs > float(args.max_smooth_overlap_abs):
        raise RuntimeError(
            "Smooth UNK overlap shard is numerically corrupted: "
            f"max abs {smooth_overlap_max_abs:.6e} exceeds "
            f"{args.max_smooth_overlap_abs:.6e}."
        )
    if smooth_pairing_max_abs_ev > float(args.max_smooth_pairing_abs_ev):
        raise RuntimeError(
            "Smooth UNK pairing shard is numerically corrupted: "
            f"max abs {smooth_pairing_max_abs_ev:.6e} eV exceeds "
            f"{args.max_smooth_pairing_abs_ev:.6e} eV."
        )

    timing["total_s"] = float(time.perf_counter() - started)
    summary = {
        "kind": "paw_complete_unk_delta_bvk_translation_v1",
        "basis_id": str(args.basis_id),
        "translation_index": int(translation_index),
        "translation_lattice": [int(value) for value in translation],
        "translation_cartesian_angstrom": [float(value) for value in translation_cart],
        "bvk_translations": translations.tolist(),
        "bvk_phase_unitarity_max_abs": float(phase_error),
        "grid_dimensions": [int(value) for value in dimensions],
        "num_grid_points": int(total_grid),
        "grid_metric": "cell_average_1_over_Ngrid",
        "num_wannier": int(checkpoint.num_wannier),
        "num_bands": int(checkpoint.num_bands),
        "raw_band_offset_zero_based": int(args.raw_band_offset),
        "num_kpoints": int(checkpoint.num_kpoints),
        "mp_grid": [int(value) for value in checkpoint.mp_grid],
        "kpoint_processing_order_1based": [int(value + 1) for value in k_order],
        "profiles": [asdict(profile) for profile in profiles],
        "profile_hash": profile_hash,
        "paw_formula": "Delta_AE=Delta_smooth+BvK_sum P^dagger(D_AE[Delta]-D_PS[Delta])P*",
        "norm_formula": "S_AE=S_smooth+BvK_sum P^dagger QION_lm P",
        "pairing_basis": "localized Wannier90 basis in the declared home-cell gauge",
        "home_cell_gauge": {
            "mode": "translated" if args.home_shifts is not None else "checkpoint_native",
            "definition": (
                "centre_translated=centre_checkpoint+shift@cell; "
                "U_translated(k)=U_checkpoint(k)diag(exp(-2*pi*i*k.shift))"
            ),
            "nonzero_shift_count": int(np.count_nonzero(np.any(home_shifts != 0, axis=1))),
            "nonzero_xy_shift_count": int(np.count_nonzero(np.any(home_shifts[:, :2] != 0, axis=1))),
            "unique_shift_count": int(np.unique(home_shifts, axis=0).shape[0]),
        },
        "lowdin_applied": False,
        "cproj_metadata": cproj_metadata,
        "quadrature_checks": quadrature_checks,
        "smooth_overlap": {**_matrix_stats(smooth_overlap), "hermiticity_max_abs": _hermiticity_error(smooth_overlap)},
        "norm_augmentation": {
            **_matrix_stats(norm_augmentation),
            "hermiticity_max_abs": _hermiticity_error(norm_augmentation),
        },
        "total_overlap": {**_matrix_stats(total_overlap), "hermiticity_max_abs": _hermiticity_error(total_overlap)},
        "pairing": [
            {
                "profile": profile.name,
                "smooth": _matrix_stats(smooth_pairing[index]),
                "augmentation": _matrix_stats(pairing_augmentation[index]),
                "total": _matrix_stats(total_pairing[index]),
                "total_symmetry_max_abs": _symmetry_error(total_pairing[index]),
            }
            for index, profile in enumerate(profiles)
        ],
        "inputs": {
            "checkpoint": {**_fingerprint(args.checkpoint), "sha256": _small_file_sha256(args.checkpoint)},
            "home_shifts": home_shift_input,
            "cproj": _fingerprint(args.cproj),
            "poscar": {**_fingerprint(args.poscar), "sha256": _small_file_sha256(args.poscar)},
            "potcar": {**_fingerprint(args.potcar), "sha256": _small_file_sha256(args.potcar)},
            "profiles": {**_fingerprint(args.profiles), "sha256": _small_file_sha256(args.profiles)},
            "unk_files": unk_inputs,
        },
        "bytes_read": int(bytes_read),
        "chunk_points": int(args.chunk_points),
        "matrix_workers": int(args.matrix_workers),
        "amplitude_gates": {
            "smooth_overlap_max_abs": smooth_overlap_max_abs,
            "smooth_overlap_limit": float(args.max_smooth_overlap_abs),
            "smooth_pairing_max_abs_ev": smooth_pairing_max_abs_ev,
            "smooth_pairing_limit_ev": float(args.max_smooth_pairing_abs_ev),
            "status": "passed",
        },
        "timing_s": timing,
        "thread_environment": {
            name: os.environ.get(name, "")
            for name in ("SLURM_CPUS_PER_TASK", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_npz_atomic(
        args.output,
        metadata_json=np.asarray(json.dumps(summary, sort_keys=True)),
        smooth_overlap=smooth_overlap,
        norm_augmentation=norm_augmentation,
        smooth_pairing=smooth_pairing,
        pairing_augmentation=pairing_augmentation,
    )
    print(json.dumps({"output": str(args.output.resolve()), **timing}, indent=2), flush=True)


if __name__ == "__main__":
    main()
