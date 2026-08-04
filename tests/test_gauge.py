from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from pinning_algorithm.gauge import (
    boundary_overlap_initial_unitary,
    boundary_hamiltonian_mismatch,
    optimize_boundary_gauge,
    transform_cross_overlap_defect_rows,
    transform_hamiltonian,
    transform_pairing,
    unitary_error,
)
from pinning_algorithm.production_cli import _run_gauge


def _rotation(dimension: int, first: int, second: int, angle: float) -> np.ndarray:
    result = np.eye(dimension, dtype=np.complex128)
    cosine = np.cos(angle)
    sine = np.sin(angle)
    result[first, first] = cosine
    result[second, second] = cosine
    result[first, second] = sine
    result[second, first] = -sine
    return result


def test_mismatch_only_global_gauge_reduces_boundary_objective() -> None:
    clean = {
        (0, 0, 0): np.array(
            [
                [-0.8, 0.10, 0.03, 0.00],
                [0.10, -0.2, 0.04, 0.02],
                [0.03, 0.04, 0.5, 0.09],
                [0.00, 0.02, 0.09, 1.1],
            ],
            dtype=np.complex128,
        ),
        (1, 0, 0): np.array(
            [
                [0.02, 0.03, 0.01, 0.00],
                [-0.01, 0.04, 0.02, 0.01],
                [0.00, 0.01, -0.03, 0.05],
                [0.01, 0.00, -0.02, 0.01],
            ],
            dtype=np.complex128,
        ),
    }
    target = _rotation(4, 0, 2, 0.24) @ _rotation(4, 1, 3, -0.17)
    defect = {
        translation: target @ block @ target.conjugate().T
        for translation, block in clean.items()
    }
    before = boundary_hamiltonian_mismatch(
        np.eye(4),
        defect_hoppings=defect,
        clean_host_hoppings=clean,
        boundary_indices=[0, 1, 2, 3],
    )
    result = optimize_boundary_gauge(
        defect_hoppings=defect,
        clean_host_hoppings=clean,
        boundary_indices=[0, 1, 2, 3],
        max_iterations=300,
    )

    assert before > 1.0e-4
    assert result.objective_after_ev2 < 1.0e-10 * result.objective_before_ev2
    assert unitary_error(result.unitary) < 1.0e-10
    assert "lambda" not in result.history[0]


def test_boundary_overlap_polar_initialization_is_unitary_and_parameter_free() -> None:
    target = _rotation(5, 0, 3, 0.19) @ _rotation(5, 1, 4, -0.23)
    overlap = target @ np.diag([0.98, 0.96, 0.95, 0.99, 0.97])
    initial = boundary_overlap_initial_unitary(
        overlap,
        boundary_indices=[0, 1, 3],
    )

    assert unitary_error(initial) < 1.0e-12
    np.testing.assert_allclose(initial, target, atol=1.0e-12)


def test_gauge_cli_records_basis_and_hashed_polar_initialization(tmp_path: Path) -> None:
    clean = np.diag([-0.8, -0.2, 0.4, 1.0]).astype(np.complex128)
    target = _rotation(4, 0, 2, 0.21) @ _rotation(4, 1, 3, -0.16)
    defect = target @ clean @ target.conjugate().T
    np.savez(tmp_path / "defect.npz", R_0_0_0=defect)
    np.savez(tmp_path / "clean.npz", R_0_0_0=clean)
    np.save(tmp_path / "boundary.npy", np.arange(4, dtype=int))
    np.save(tmp_path / "host_overlap.npy", target)
    config = {
        "localized_basis_id": "localized",
        "clean_host_basis_id": "clean-host",
        "final_basis_id": "global-final",
        "defect_hoppings": "defect.npz",
        "clean_host_hoppings": "clean.npz",
        "boundary_indices": "boundary.npy",
        "host_cross_overlap": "host_overlap.npy",
        "max_iterations": 10,
    }
    config_path = tmp_path / "gauge.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    payload = _run_gauge(config_path, tmp_path / "gauge")
    on_disk = json.loads((tmp_path / "gauge" / "gauge_summary.json").read_text())

    assert payload["production_use_allowed"] is True
    assert on_disk["initialization"]["mode"] == "boundary_core_polar_from_host_cross_overlap"
    assert on_disk["initialization"]["overlap_enters_objective"] is False
    assert on_disk["localized_basis_id"] == "localized"
    assert len(on_disk["unitary_sha256"]) == 64


def test_basis_transforms_use_hamiltonian_and_pairing_conventions() -> None:
    rng = np.random.default_rng(4521)
    raw_q = rng.normal(size=(5, 5)) + 1.0j * rng.normal(size=(5, 5))
    q, _ = np.linalg.qr(raw_q)
    raw_h = rng.normal(size=(5, 5)) + 1.0j * rng.normal(size=(5, 5))
    hamiltonian = raw_h + raw_h.conjugate().T
    raw_delta = rng.normal(size=(5, 5)) + 1.0j * rng.normal(size=(5, 5))
    pairing = raw_delta + raw_delta.T

    transformed_h = transform_hamiltonian(hamiltonian, q)
    transformed_delta = transform_pairing(pairing, q)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(transformed_h),
        np.linalg.eigvalsh(hamiltonian),
        atol=1.0e-11,
    )
    np.testing.assert_allclose(transformed_delta, transformed_delta.T, atol=1.0e-11)

    cross = rng.normal(size=(5, 3)) + 1.0j * rng.normal(size=(5, 3))
    np.testing.assert_allclose(
        transform_cross_overlap_defect_rows(cross, q),
        q.conjugate().T @ cross,
    )
