from __future__ import annotations

import numpy as np

from pinning_algorithm import build_defect_patch, build_finite_hamiltonian, build_finite_overlap
from pinning_algorithm.models import TightBindingModel, make_atom_orbital_model
from pinning_algorithm.structures import CrystalStructure


CELL = np.eye(3)


def _structure(species: list[str], positions: list[list[float]]) -> CrystalStructure:
    return CrystalStructure(cell=CELL, species=tuple(species), frac_positions=np.asarray(positions, dtype=float))


def _model(structure: CrystalStructure, counts: list[int], onsite: np.ndarray, extra_hops: dict[tuple[int, int, int], np.ndarray] | None = None) -> TightBindingModel:
    hoppings = {(0, 0, 0): np.asarray(onsite, dtype=np.complex128)}
    if extra_hops:
        hoppings.update(extra_hops)
    return make_atom_orbital_model(
        cell=CELL,
        atom_positions_frac=structure.frac_positions,
        orbital_counts=counts,
        hoppings=hoppings,
    )


def test_vacancy_patch_deletes_missing_atom() -> None:
    clean = _structure(["Fe", "Se"], [[0.0, 0.0, 0.5], [0.5, 0.5, 0.5]])
    defect = _structure(["Fe"], [[0.0, 0.0, 0.5]])
    clean_model = _model(clean, [1, 1], np.diag([1.0, 2.0]))
    defect_model = _model(defect, [1], np.array([[10.0]]))
    patch = build_defect_patch(clean, defect, clean_model, defect_model)
    finite = build_finite_hamiltonian(patch, lattice_shape=(1, 1))

    assert finite.summary["n_particle_dim"] == 1
    np.testing.assert_allclose(finite.h0.toarray(), np.array([[10.0]]))


def test_interstitial_patch_adds_extra_orbitals() -> None:
    clean = _structure(["Fe"], [[0.0, 0.0, 0.5]])
    defect = _structure(["Fe", "Fe"], [[0.0, 0.0, 0.5], [0.5, 0.5, 0.5]])
    clean_model = _model(clean, [1], np.array([[1.0]]))
    defect_h0 = np.array([[2.0, 0.3, 0.4], [0.3, 3.0, 0.2], [0.4, 0.2, 4.0]], dtype=np.complex128)
    defect_model = _model(defect, [1, 2], defect_h0)
    patch = build_defect_patch(clean, defect, clean_model, defect_model)
    finite = build_finite_hamiltonian(patch, lattice_shape=(1, 1))

    assert patch.summary["extra_patch_atom_count"] == 1
    assert finite.summary["n_particle_dim"] == 3
    np.testing.assert_allclose(finite.h0.toarray(), defect_h0)


def test_changed_orbital_count_substitution_uses_defect_basis() -> None:
    clean = _structure(["Fe"], [[0.0, 0.0, 0.5]])
    defect = _structure(["Cu"], [[0.0, 0.0, 0.5]])
    clean_model = _model(clean, [1], np.array([[1.0]]))
    defect_h0 = np.array([[4.0, 0.7], [0.7, 5.0]], dtype=np.complex128)
    defect_model = _model(defect, [2], defect_h0)
    patch = build_defect_patch(clean, defect, clean_model, defect_model, defect_to_clean_species={"Cu": "Fe"})
    finite = build_finite_hamiltonian(patch, lattice_shape=(1, 1))

    assert finite.summary["n_particle_dim"] == 2
    np.testing.assert_allclose(finite.h0.toarray(), defect_h0)


def test_clean_background_is_retained_outside_patch() -> None:
    clean = _structure(["Fe"], [[0.0, 0.0, 0.5]])
    defect = _structure(["Fe"], [[0.0, 0.0, 0.5]])
    clean_model = _model(
        clean,
        [1],
        np.array([[1.0]]),
        {
            (1, 0, 0): np.array([[0.25]], dtype=np.complex128),
            (-1, 0, 0): np.array([[0.25]], dtype=np.complex128),
        },
    )
    defect_model = _model(defect, [1], np.array([[9.0]]))
    patch = build_defect_patch(clean, defect, clean_model, defect_model)
    finite = build_finite_hamiltonian(patch, lattice_shape=(2, 1), patch_origin_cells=(0, 0))

    expected = np.array([[9.0, 0.25], [0.25, 1.0]], dtype=np.complex128)
    np.testing.assert_allclose(finite.h0.toarray(), expected)


def test_overlap_installs_paw_cross_blocks_in_shared_basis() -> None:
    clean = _structure(["Fe"], [[0.0, 0.0, 0.5]])
    defect = _structure(["Fe", "Fe"], [[0.0, 0.0, 0.5], [0.5, 0.5, 0.5]])
    clean_model = _model(clean, [1], np.array([[1.0]]))
    defect_model = _model(defect, [1, 2], np.diag([2.0, 3.0, 4.0]).astype(np.complex128))
    patch = build_defect_patch(clean, defect, clean_model, defect_model)
    finite_h0 = build_finite_hamiltonian(patch, lattice_shape=(2, 1), patch_origin_cells=(0, 0))
    finite_s = build_finite_overlap(
        patch,
        lattice_shape=(2, 1),
        patch_origin_cells=(0, 0),
        cross_overlap_blocks={
            (0, (1, 0, 0)): np.array([[0.11 + 0.02j]], dtype=np.complex128),
            (("extra", 1), (1, 0, 0)): np.array([[0.20], [0.03 - 0.04j]], dtype=np.complex128),
        },
    )

    expected = np.eye(4, dtype=np.complex128)
    expected[0, 3] = 0.11 + 0.02j
    expected[3, 0] = 0.11 - 0.02j
    expected[1, 3] = 0.20
    expected[3, 1] = 0.20
    expected[2, 3] = 0.03 - 0.04j
    expected[3, 2] = 0.03 + 0.04j
    assert finite_s.orbital_labels == finite_h0.orbital_labels
    np.testing.assert_allclose(finite_s.s.toarray(), expected)
    assert float(np.min(np.linalg.eigvalsh(finite_s.s.toarray()))) > 0.0

