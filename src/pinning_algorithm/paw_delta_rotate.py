#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _matrix_stats(before: np.ndarray, after: np.ndarray) -> dict[str, object]:
    before_norm = float(np.linalg.norm(before))
    after_norm = float(np.linalg.norm(after))
    return {
        "shape": [int(value) for value in before.shape],
        "input_frobenius_ev": before_norm,
        "output_frobenius_ev": after_norm,
        "frobenius_invariance_abs_ev": abs(after_norm - before_norm),
        "input_symmetry_max_abs_ev": float(np.max(np.abs(before - before.T))),
        "output_symmetry_max_abs_ev": float(np.max(np.abs(after - after.T))),
        "input_max_abs_ev": float(np.max(np.abs(before))),
        "output_max_abs_ev": float(np.max(np.abs(after))),
        "input_offdiag_frobenius_ev": float(
            np.linalg.norm(before - np.diag(np.diag(before)))
        ),
        "output_offdiag_frobenius_ev": float(
            np.linalg.norm(after - np.diag(np.diag(after)))
        ),
    }


def _source_cases(input_dir: Path) -> list[tuple[str, Path, Path]]:
    no_vortex = input_dir / "no_vortex_delta_ae_ev.npy"
    if not no_vortex.is_file():
        raise FileNotFoundError(f"Missing no-vortex pairing matrix: {no_vortex}")
    cases = [("no_vortex", no_vortex, Path("no_vortex_delta_ae_ev.npy"))]
    vortex_paths = sorted(input_dir.glob("*/vortex_delta_ae_ev.npy"))
    if not vortex_paths:
        raise FileNotFoundError(f"No */vortex_delta_ae_ev.npy matrices found in {input_dir}.")
    cases.extend(
        (
            f"{path.parent.name}_vortex",
            path,
            Path(path.parent.name) / "vortex_delta_ae_ev.npy",
        )
        for path in vortex_paths
    )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Transform PAW-complete pairing matrices from the original localized "
            "Wannier basis into the fixed global boundary-matched gauge."
        )
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--global-gauge", type=Path, required=True)
    parser.add_argument(
        "--gauge-summary",
        type=Path,
        required=True,
        help="Converged gauge_summary.json emitted with --global-gauge.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--unitarity-tolerance", type=float, default=1.0e-9)
    parser.add_argument("--symmetry-tolerance-ev", type=float, default=1.0e-10)
    parser.add_argument("--norm-invariance-tolerance-ev", type=float, default=1.0e-10)
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    source_summary_path = input_dir / "summary.json"
    source_summary = json.loads(source_summary_path.read_text())
    required_source_flags = {
        "production_use_allowed": True,
        "lowdin_applied": False,
        "paw_one_centre_pairing_augmentation_included": True,
        "full_born_von_karman_domain_included": True,
    }
    for key, expected in required_source_flags.items():
        if source_summary.get(key) != expected:
            raise ValueError(
                f"Input reduction summary has {key}={source_summary.get(key)!r}; "
                f"expected {expected!r}."
            )

    gauge_path = args.global_gauge.resolve()
    q = np.asarray(np.load(gauge_path), dtype=np.complex128)
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ValueError(f"Expected a square gauge matrix, got {q.shape}.")
    identity = np.eye(q.shape[0], dtype=np.complex128)
    unitarity = float(np.max(np.abs(q.conjugate().T @ q - identity)))
    if unitarity > float(args.unitarity_tolerance):
        raise ValueError(
            f"Global gauge is not unitary: {unitarity:.6e} > "
            f"{float(args.unitarity_tolerance):.6e}."
        )
    gauge_summary_path = args.gauge_summary.resolve()
    gauge_summary = json.loads(gauge_summary_path.read_text(encoding="utf-8"))
    required_gauge_flags = {
        "kind": "boundary_hamiltonian_mismatch_only_global_gauge_v2",
        "status": "passed",
        "production_use_allowed": True,
        "converged": True,
        "regularizer": None,
    }
    for key, expected in required_gauge_flags.items():
        if gauge_summary.get(key) != expected:
            raise ValueError(
                f"Gauge summary has {key}={gauge_summary.get(key)!r}; "
                f"expected {expected!r}."
            )
    source_basis_id = str(source_summary.get("basis_id", "")).strip()
    localized_basis_id = str(gauge_summary.get("localized_basis_id", "")).strip()
    final_basis_id = str(gauge_summary.get("final_basis_id", "")).strip()
    if not source_basis_id or source_basis_id != localized_basis_id:
        raise ValueError(
            "PAW reduction and gauge summary localized basis identifiers differ."
        )
    if not final_basis_id:
        raise ValueError("Gauge summary has no final_basis_id.")
    gauge_digest = _sha256(gauge_path)
    if gauge_summary.get("unitary_sha256") != gauge_digest:
        raise ValueError("Gauge summary SHA-256 does not match --global-gauge.")
    if float(gauge_summary["objective_after_ev2"]) > float(
        gauge_summary["objective_before_ev2"]
    ):
        raise ValueError("Gauge summary reports an increased boundary mismatch.")

    output_dir.mkdir(parents=True, exist_ok=True)
    case_summaries: dict[str, object] = {}
    for case, source, relative_destination in _source_cases(input_dir):
        delta = np.asarray(np.load(source), dtype=np.complex128)
        if delta.shape != q.shape:
            raise ValueError(
                f"{case}: Delta shape {delta.shape} differs from Q shape {q.shape}."
            )
        # W_selected = W_localized Q, hence Delta_selected = Q^dagger Delta_localized Q*.
        transformed = q.conjugate().T @ delta @ q.conjugate()
        stats = _matrix_stats(delta, transformed)
        if float(stats["frobenius_invariance_abs_ev"]) > float(
            args.norm_invariance_tolerance_ev
        ):
            raise RuntimeError(f"{case}: pairing Frobenius norm was not preserved.")
        if float(stats["output_symmetry_max_abs_ev"]) > float(args.symmetry_tolerance_ev):
            raise RuntimeError(f"{case}: transformed pairing matrix is not symmetric.")

        destination = output_dir / relative_destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(destination, transformed)
        case_summaries[case] = {
            "input_file": str(source.resolve()),
            "input_sha256": _sha256(source),
            "output_file": str(destination.resolve()),
            "output_sha256": _sha256(destination),
            **stats,
        }

    payload = {
        "kind": "paw_complete_delta_global_gauge_congruence_v1",
        "status": "passed",
        "production_use_allowed": True,
        "basis_input": "original localized orthonormal Wannier90 checkpoint basis",
        "basis_output": "fixed global defect gauge used by the stitched H0 and S matrices",
        "basis_input_id": source_basis_id,
        "basis_output_id": final_basis_id,
        "basis_convention": "W_selected = W_localized Q",
        "pairing_transform": "Delta_selected = Q^dagger Delta_localized Q*",
        "lowdin_applied": False,
        "paw_complete_all_electron_pairing": True,
        "same_fixed_q_for_all_cases": True,
        "source_reduction_summary": str(source_summary_path.resolve()),
        "source_reduction_summary_sha256": _sha256(source_summary_path),
        "source_gauge_summary": str(gauge_summary_path),
        "source_gauge_summary_sha256": _sha256(gauge_summary_path),
        "global_gauge_file": str(gauge_path),
        "global_gauge_sha256": gauge_digest,
        "q_unitarity_max_abs": unitarity,
        "unitarity_tolerance": float(args.unitarity_tolerance),
        "symmetry_tolerance_ev": float(args.symmetry_tolerance_ev),
        "norm_invariance_tolerance_ev": float(args.norm_invariance_tolerance_ev),
        "cases": case_summaries,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
