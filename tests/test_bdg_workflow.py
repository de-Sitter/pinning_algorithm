from __future__ import annotations

import numpy as np

from pinning_algorithm.bdg import bdg_free_energy, build_bdg_hamiltonian, pinning_energy_cycle
from pinning_algorithm.workflow import compute_four_configuration_cycle


def test_bdg_hamiltonian_has_particle_hole_symmetric_spectrum() -> None:
    h0 = np.diag([-0.3, 0.4]).astype(np.complex128)
    delta = np.array([[0.0, 0.02], [0.02, 0.0]], dtype=np.complex128)
    bdg = build_bdg_hamiltonian(h0, delta)
    eig = np.linalg.eigvalsh(bdg)

    np.testing.assert_allclose(eig, -eig[::-1], atol=1.0e-12)


def test_generalized_overlap_bdg_free_energy_runs_with_positive_metric() -> None:
    h0 = np.diag([-0.2, 0.5]).astype(np.complex128)
    delta = np.array([[0.01, 0.0], [0.0, 0.02]], dtype=np.complex128)
    overlap = np.array([[1.0, 0.05], [0.05, 1.1]], dtype=np.complex128)
    result = bdg_free_energy(h0, delta, overlap=overlap, condensation_energy_ev=0.003)

    assert result.eigenvalues.shape == (4,)
    assert result.total_free_energy_ev == result.quasiparticle_energy_ev + result.condensation_energy_ev


def test_pinning_energy_cycle_uses_four_configuration_definition() -> None:
    cycle = pinning_energy_cycle(
        pinned_vortex_ev=-10.0,
        pinned_no_vortex_ev=-9.7,
        reference_vortex_ev=-10.2,
        reference_no_vortex_ev=-9.8,
    )

    assert np.isclose(cycle.pinned_delta_ev, -0.3)
    assert np.isclose(cycle.reference_delta_ev, -0.4)
    assert np.isclose(cycle.pinning_energy_ev, 0.1)
    assert np.isclose(cycle.pinning_energy_mev, 100.0)


def test_four_case_workflow_computes_cycle_from_case_matrices() -> None:
    h0 = np.diag([-0.1, 0.2]).astype(np.complex128)
    hamiltonians = {
        "pinned_vortex": h0,
        "pinned_no_vortex": h0 + 0.01 * np.eye(2),
        "reference_vortex": h0 + 0.02 * np.eye(2),
        "reference_no_vortex": h0 + 0.03 * np.eye(2),
    }

    def pairing(_case: str, matrix: np.ndarray) -> np.ndarray:
        return 0.01 * np.eye(matrix.shape[0], dtype=np.complex128)

    results, cycle = compute_four_configuration_cycle(hamiltonians, pairing)

    assert set(results) == set(hamiltonians)
    assert np.isfinite(cycle.pinning_energy_ev)

