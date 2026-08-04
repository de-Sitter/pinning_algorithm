#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _normalized_inputs(metadata: dict[str, object]) -> dict[str, object]:
    inputs = metadata.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("A translation shard has no input-provenance mapping.")
    required = ("checkpoint", "home_shifts", "cproj", "poscar", "potcar", "profiles", "unk_files")
    missing = [key for key in required if key not in inputs]
    if missing:
        raise ValueError(f"A translation shard is missing input provenance: {missing}.")
    unk_files = inputs["unk_files"]
    if not isinstance(unk_files, list) or not unk_files:
        raise ValueError("A translation shard must record every UNK input fingerprint.")
    normalized = dict(inputs)
    normalized["unk_files"] = sorted(
        unk_files,
        key=lambda item: str(item.get("path", "")) if isinstance(item, dict) else "",
    )
    return normalized


def _worker_invariants(metadata: dict[str, object]) -> dict[str, object]:
    required = (
        "kind",
        "basis_id",
        "bvk_translations",
        "bvk_phase_unitarity_max_abs",
        "grid_dimensions",
        "num_grid_points",
        "num_wannier",
        "num_bands",
        "raw_band_offset_zero_based",
        "num_kpoints",
        "mp_grid",
        "profiles",
        "profile_hash",
        "home_cell_gauge",
        "lowdin_applied",
        "cproj_metadata",
        "quadrature_checks",
        "amplitude_gates",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(f"A translation shard is missing metadata: {missing}.")
    amplitude_gates = metadata["amplitude_gates"]
    if not isinstance(amplitude_gates, dict):
        raise ValueError("A translation shard has invalid amplitude-gate metadata.")
    amplitude_invariants = {
        key: amplitude_gates.get(key)
        for key in ("smooth_overlap_limit", "smooth_pairing_limit_ev", "status")
    }
    invariants = {
        key: metadata[key]
        for key in required
        if key not in ("bvk_phase_unitarity_max_abs", "amplitude_gates")
    }
    invariants["amplitude_gates"] = amplitude_invariants
    invariants["inputs"] = _normalized_inputs(metadata)
    return invariants


def _orthonormality_stats(matrix: np.ndarray) -> dict[str, object]:
    hermitian = 0.5 * (matrix + matrix.conjugate().T)
    eigenvalues = np.linalg.eigvalsh(hermitian)
    identity = np.eye(matrix.shape[0], dtype=np.complex128)
    delta = hermitian - identity
    return {
        "dimension": int(matrix.shape[0]),
        "identity_max_abs": float(np.max(np.abs(delta))),
        "identity_relative_frobenius": float(np.linalg.norm(delta) / np.sqrt(matrix.shape[0])),
        "hermiticity_max_abs": float(np.max(np.abs(matrix - matrix.conjugate().T))),
        "eigenvalue_min": float(eigenvalues[0]),
        "eigenvalue_max": float(eigenvalues[-1]),
        "condition_number": float(eigenvalues[-1] / eigenvalues[0]),
        "diagonal_min": float(np.min(np.real(np.diag(hermitian)))),
        "diagonal_max": float(np.max(np.real(np.diag(hermitian)))),
    }


def _matrix_stats(matrix: np.ndarray) -> dict[str, object]:
    return {
        "shape": [int(value) for value in matrix.shape],
        "max_abs": float(np.max(np.abs(matrix))),
        "frobenius": float(np.linalg.norm(matrix)),
        "finite": bool(np.all(np.isfinite(matrix))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reduce all BvK translation shards into PAW-complete Delta matrices.")
    parser.add_argument("--partial-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overlap-tolerance", type=float, default=2.0e-5)
    parser.add_argument("--symmetry-tolerance-ev", type=float, default=1.0e-10)
    args = parser.parse_args()

    paths = sorted(args.partial_dir.glob("translation_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No translation_*.npz files found in {args.partial_dir}.")

    metadata: list[dict[str, object]] = []
    smooth_overlap = None
    norm_augmentation = None
    smooth_pairing = None
    pairing_augmentation = None
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            item = json.loads(str(data["metadata_json"].item()))
            metadata.append(item)
            if smooth_overlap is None:
                smooth_overlap = np.zeros_like(data["smooth_overlap"])
                norm_augmentation = np.zeros_like(data["norm_augmentation"])
                smooth_pairing = np.zeros_like(data["smooth_pairing"])
                pairing_augmentation = np.zeros_like(data["pairing_augmentation"])
            smooth_overlap += data["smooth_overlap"]
            norm_augmentation += data["norm_augmentation"]
            smooth_pairing += data["smooth_pairing"]
            pairing_augmentation += data["pairing_augmentation"]

    if any(
        value is None
        for value in (
            smooth_overlap,
            norm_augmentation,
            smooth_pairing,
            pairing_augmentation,
        )
    ):
        raise RuntimeError("No complete PAW matrices were accumulated from the shards.")

    reference = metadata[0]
    expected_translations = [tuple(int(value) for value in row) for row in reference["bvk_translations"]]
    actual_by_index = {
        int(item["translation_index"]): tuple(int(value) for value in item["translation_lattice"])
        for item in metadata
    }
    profile_hashes = {str(item["profile_hash"]) for item in metadata}
    checkpoint_paths = {str(item["inputs"]["checkpoint"]["path"]) for item in metadata}
    cproj_paths = {str(item["inputs"]["cproj"]["path"]) for item in metadata}
    provenance_failures: list[str] = []
    if len(paths) != len(expected_translations):
        provenance_failures.append("Translation shard count differs from the BvK domain.")
    if sorted(actual_by_index) != list(range(len(expected_translations))):
        provenance_failures.append("Translation indices are missing or duplicated.")
    elif any(
        actual_by_index[index] != expected_translations[index]
        for index in range(len(expected_translations))
    ):
        provenance_failures.append("A translation index is paired with the wrong lattice vector.")
    reference_invariants = _canonical_json(_worker_invariants(reference))
    if any(
        _canonical_json(_worker_invariants(item)) != reference_invariants
        for item in metadata[1:]
    ):
        provenance_failures.append(
            "Translation shards do not share one checkpoint, UNK set, CPROJ, "
            "POSCAR, POTCAR, profile, grid, band map, and home-cell gauge."
        )
    if any(str(item.get("kind")) != "paw_complete_unk_delta_bvk_translation_v1" for item in metadata):
        provenance_failures.append("A partial is not a production PAW translation shard.")
    if any(bool(item.get("lowdin_applied")) for item in metadata):
        provenance_failures.append("A translation shard applied a forbidden Lowdin transform.")
    if any(
        float(item.get("bvk_phase_unitarity_max_abs", np.inf)) > 1.0e-10
        for item in metadata
    ):
        provenance_failures.append("A translation shard failed BvK phase unitarity.")
    if any(
        not isinstance(item.get("amplitude_gates"), dict)
        or item["amplitude_gates"].get("status") != "passed"
        for item in metadata
    ):
        provenance_failures.append("A translation shard failed its amplitude gate.")
    provenance_ok = not provenance_failures

    total_overlap = smooth_overlap + norm_augmentation
    total_overlap = 0.5 * (total_overlap + total_overlap.conjugate().T)
    total_pairing = smooth_pairing + pairing_augmentation
    total_pairing = 0.5 * (total_pairing + total_pairing.transpose(0, 2, 1))
    overlap_stats = _orthonormality_stats(total_overlap)
    smooth_overlap_stats = _orthonormality_stats(smooth_overlap)
    profile_entries = reference["profiles"]
    pairing_stats = []
    max_symmetry = 0.0
    for profile_index, profile in enumerate(profile_entries):
        symmetry = float(np.max(np.abs(total_pairing[profile_index] - total_pairing[profile_index].T)))
        max_symmetry = max(max_symmetry, symmetry)
        pairing_stats.append(
            {
                "profile": profile["name"],
                "smooth": _matrix_stats(smooth_pairing[profile_index]),
                "augmentation": _matrix_stats(pairing_augmentation[profile_index]),
                "all_electron": _matrix_stats(total_pairing[profile_index]),
                "all_electron_symmetry_max_abs_ev": symmetry,
            }
        )

    failures: list[str] = list(provenance_failures)
    if float(overlap_stats["identity_max_abs"]) > float(args.overlap_tolerance):
        failures.append(
            f"PAW-completed Wannier overlap identity error {overlap_stats['identity_max_abs']:.6e} "
            f"exceeds {args.overlap_tolerance:.6e}."
        )
    if max_symmetry > float(args.symmetry_tolerance_ev):
        failures.append(
            f"Pairing symmetry error {max_symmetry:.6e} eV exceeds {args.symmetry_tolerance_ev:.6e} eV."
        )
    if not all(bool(entry["all_electron"]["finite"]) for entry in pairing_stats):
        failures.append("A PAW-complete pairing matrix contains non-finite values.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "wannier_overlap_smooth_bvk.npy", smooth_overlap)
    np.save(args.output_dir / "wannier_overlap_paw_augmentation_bvk.npy", norm_augmentation)
    np.save(args.output_dir / "wannier_overlap_all_electron_bvk.npy", total_overlap)
    np.save(args.output_dir / "pairing_smooth_bvk_ev.npy", smooth_pairing)
    np.save(args.output_dir / "pairing_paw_augmentation_bvk_ev.npy", pairing_augmentation)
    np.save(args.output_dir / "pairing_all_electron_bvk_ev.npy", total_pairing)
    for profile_index, profile in enumerate(profile_entries):
        name = str(profile["name"])
        if name == "no_vortex":
            destination = args.output_dir / "no_vortex_delta_ae_ev.npy"
        else:
            label = name[: -len("_vortex")] if name.endswith("_vortex") else name
            (args.output_dir / label).mkdir(parents=True, exist_ok=True)
            destination = args.output_dir / label / "vortex_delta_ae_ev.npy"
        np.save(destination, total_pairing[profile_index])

    summary = {
        "kind": "paw_complete_unk_delta_bvk_reduction_v1",
        "status": "passed" if not failures else "failed",
        "production_use_allowed": not failures,
        "failures": failures,
        "partial_dir": str(args.partial_dir.resolve()),
        "partial_files": [str(path.resolve()) for path in paths],
        "translation_count": int(len(paths)),
        "expected_translation_count": int(len(expected_translations)),
        "translation_provenance_passed": bool(provenance_ok),
        "translation_provenance_failures": provenance_failures,
        "profile_hash": next(iter(profile_hashes)) if len(profile_hashes) == 1 else None,
        "checkpoint": next(iter(checkpoint_paths)) if len(checkpoint_paths) == 1 else None,
        "cproj": next(iter(cproj_paths)) if len(cproj_paths) == 1 else None,
        "basis": "original localized orthonormal Wannier90 checkpoint basis",
        "basis_id": str(reference["basis_id"]),
        "lowdin_applied": False,
        "paw_one_centre_pairing_augmentation_included": True,
        "full_born_von_karman_domain_included": True,
        "smooth_overlap_stats": smooth_overlap_stats,
        "paw_completed_overlap_stats": overlap_stats,
        "pairing": pairing_stats,
        "max_pairing_symmetry_error_ev": float(max_symmetry),
        "overlap_tolerance": float(args.overlap_tolerance),
        "symmetry_tolerance_ev": float(args.symmetry_tolerance_ev),
        "worker_summaries": metadata,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: summary[key] for key in ("status", "production_use_allowed", "failures", "paw_completed_overlap_stats", "max_pairing_symmetry_error_ev")}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
