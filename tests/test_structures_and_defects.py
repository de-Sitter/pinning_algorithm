from __future__ import annotations

import numpy as np

from pinning_algorithm import PointDefect, apply_point_defect, build_defect_patch, build_supercell
from pinning_algorithm.models import make_atom_orbital_model
from pinning_algorithm.structures import CrystalStructure


CELL = np.eye(3)


def _structure(species: list[str], positions: list[list[float]]) -> CrystalStructure:
    return CrystalStructure(cell=CELL, species=tuple(species), frac_positions=np.asarray(positions, dtype=float))


def test_supercell_and_point_defect_construction() -> None:
    primitive = _structure(["A", "B"], [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    clean = build_supercell(primitive, (2, 1, 1))
    vacancy = apply_point_defect(clean, PointDefect(kind="vacancy", species="B", anchor=1))
    substitution = apply_point_defect(clean, PointDefect(kind="substitution", species="A", anchor=0, replacement_species="C"))
    interstitial = apply_point_defect(clean, PointDefect(kind="interstitial", species="D", position=(0.25, 0.25, 0.0)))

    assert clean.atom_count == 4
    assert vacancy.atom_count == 3
    assert substitution.species[0] == "C"
    assert interstitial.atom_count == 5


def test_defect_patch_classifies_vacancy_substitution_and_interstitial() -> None:
    clean = _structure(["Fe", "Se"], [[0.0, 0.0, 0.5], [0.5, 0.0, 0.5]])
    defect = _structure(["Cu", "Fe"], [[0.0, 0.0, 0.5], [0.5, 0.5, 0.5]])
    clean_model = make_atom_orbital_model(
        cell=CELL,
        atom_positions_frac=clean.frac_positions,
        orbital_counts=[1, 2],
        hoppings={(0, 0, 0): np.diag([1.0, 2.0, 3.0])},
    )
    defect_model = make_atom_orbital_model(
        cell=CELL,
        atom_positions_frac=defect.frac_positions,
        orbital_counts=[2, 1],
        hoppings={(0, 0, 0): np.diag([4.0, 5.0, 6.0])},
    )

    patch = build_defect_patch(clean, defect, clean_model, defect_model, defect_to_clean_species={"Cu": "Fe"})

    assert patch.summary["matched_atom_count"] == 1
    assert patch.summary["substitution_atom_count"] == 1
    assert patch.summary["missing_clean_atom_count"] == 1
    assert patch.summary["extra_patch_atom_count"] == 1
    assert patch.missing_clean_atoms == (1,)

