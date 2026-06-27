from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Union

import numpy as np

from .models import TightBindingModel
from .structures import CrystalStructure


AtomKey = Union[int, tuple[str, int]]


@dataclass(frozen=True)
class PatchAtom:
    """One active atom in the defect patch basis."""

    key: AtomKey
    source: str
    species: str
    clean_atom_index: int | None
    defect_atom_index: int
    clean_orbitals: tuple[int, ...]
    defect_orbitals: tuple[int, ...]


@dataclass
class DefectPatch:
    """Clean-to-defect patch mapping for a point defect."""

    clean_structure: CrystalStructure
    defect_structure: CrystalStructure
    clean_model: TightBindingModel
    defect_model: TightBindingModel
    patch_atoms: dict[AtomKey, PatchAtom]
    patch_atom_order: tuple[AtomKey, ...]
    missing_clean_atoms: tuple[int, ...]
    summary: dict[str, Any]


def _wrapped_distance(a: np.ndarray, b: np.ndarray) -> float:
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    delta -= np.rint(delta)
    return float(np.linalg.norm(delta))


def _match_atoms(
    clean_structure: CrystalStructure,
    defect_structure: CrystalStructure,
    *,
    defect_to_clean_species: Mapping[str, str] | None,
    position_tol: float,
) -> list[tuple[int, int]]:
    species_map = {} if defect_to_clean_species is None else {str(k): str(v) for k, v in defect_to_clean_species.items()}
    candidates: list[tuple[float, int, int]] = []
    for defect_index, defect_species in enumerate(defect_structure.species):
        expected_clean_species = species_map.get(defect_species, defect_species)
        for clean_index, clean_species in enumerate(clean_structure.species):
            if clean_species != expected_clean_species:
                continue
            distance = _wrapped_distance(
                defect_structure.frac_positions[defect_index],
                clean_structure.frac_positions[clean_index],
            )
            if distance <= position_tol:
                candidates.append((distance, int(clean_index), int(defect_index)))

    matched_clean: set[int] = set()
    matched_defect: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _distance, clean_index, defect_index in sorted(candidates):
        if clean_index in matched_clean or defect_index in matched_defect:
            continue
        matches.append((clean_index, defect_index))
        matched_clean.add(clean_index)
        matched_defect.add(defect_index)
    return matches


def build_defect_patch(
    clean_structure: CrystalStructure,
    defect_structure: CrystalStructure,
    clean_model: TightBindingModel,
    defect_model: TightBindingModel,
    *,
    defect_to_clean_species: Mapping[str, str] | None = None,
    position_tol: float = 1.0e-6,
) -> DefectPatch:
    """Classify the local clean-to-defect mapping for any point defect.

    Vacancies become missing clean atoms, substitutions become matched atoms
    whose species and orbital count may change, and interstitials become extra
    patch atoms with no clean counterpart.
    """

    clean_groups = clean_model.atom_orbital_groups(clean_structure.atom_count)
    defect_groups = defect_model.atom_orbital_groups(defect_structure.atom_count)
    matches = _match_atoms(
        clean_structure,
        defect_structure,
        defect_to_clean_species=defect_to_clean_species,
        position_tol=position_tol,
    )
    matched_clean = {clean_index for clean_index, _defect_index in matches}
    matched_defect = {_defect_index for _clean_index, _defect_index in matches}

    species_map = {} if defect_to_clean_species is None else {str(k): str(v) for k, v in defect_to_clean_species.items()}
    match_by_defect = {defect_index: clean_index for clean_index, defect_index in matches}
    patch_atoms: dict[AtomKey, PatchAtom] = {}
    order: list[AtomKey] = []
    substitution_count = 0
    for defect_index, defect_species in enumerate(defect_structure.species):
        clean_index = match_by_defect.get(defect_index)
        if clean_index is None:
            key: AtomKey = ("extra", int(defect_index))
            source = "extra"
            clean_orbitals: tuple[int, ...] = ()
        else:
            key = int(clean_index)
            expected_species = species_map.get(defect_species, defect_species)
            source = "matched" if defect_species == expected_species else "substitution"
            substitution_count += int(source == "substitution")
            clean_orbitals = tuple(int(x) for x in clean_groups[clean_index])
        patch_atoms[key] = PatchAtom(
            key=key,
            source=source,
            species=str(defect_species),
            clean_atom_index=None if clean_index is None else int(clean_index),
            defect_atom_index=int(defect_index),
            clean_orbitals=clean_orbitals,
            defect_orbitals=tuple(int(x) for x in defect_groups[defect_index]),
        )
        order.append(key)

    missing = tuple(
        int(clean_index)
        for clean_index in range(clean_structure.atom_count)
        if clean_index not in matched_clean
    )
    summary = {
        "matched_atom_count": len(matches),
        "substitution_atom_count": substitution_count,
        "missing_clean_atom_count": len(missing),
        "extra_patch_atom_count": defect_structure.atom_count - len(matched_defect),
        "clean_atom_count": clean_structure.atom_count,
        "defect_atom_count": defect_structure.atom_count,
        "clean_orbital_count": clean_model.orbital_count,
        "defect_orbital_count": defect_model.orbital_count,
    }
    return DefectPatch(
        clean_structure=clean_structure,
        defect_structure=defect_structure,
        clean_model=clean_model,
        defect_model=defect_model,
        patch_atoms=patch_atoms,
        patch_atom_order=tuple(order),
        missing_clean_atoms=missing,
        summary=summary,
    )
