from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class CrystalStructure:
    """Cell, species, and fractional atomic positions for one structure."""

    cell: np.ndarray
    species: tuple[str, ...]
    frac_positions: np.ndarray

    def __post_init__(self) -> None:
        self.cell = np.asarray(self.cell, dtype=float)
        self.frac_positions = np.mod(np.asarray(self.frac_positions, dtype=float), 1.0)
        self.species = tuple(str(item) for item in self.species)
        if self.cell.shape != (3, 3):
            raise ValueError("cell must have shape (3, 3).")
        if self.frac_positions.ndim != 2 or self.frac_positions.shape[1] != 3:
            raise ValueError("frac_positions must have shape (nat, 3).")
        if len(self.species) != self.frac_positions.shape[0]:
            raise ValueError("species and frac_positions length mismatch.")

    @property
    def atom_count(self) -> int:
        return len(self.species)


@dataclass(frozen=True)
class PointDefect:
    """Material-independent point-defect description.

    ``kind`` is one of ``vacancy``, ``substitution``, or ``interstitial``.
    For vacancies and substitutions, ``anchor`` is the atom index in the clean
    structure to remove or replace.  For interstitials, ``position`` supplies
    the fractional coordinate of the inserted atom.
    """

    kind: str
    species: str
    anchor: int | None = None
    replacement_species: str | None = None
    position: tuple[float, float, float] | None = None


def _as_repeats(repeats: Sequence[int]) -> np.ndarray:
    values = np.asarray(repeats, dtype=int)
    if values.shape != (3,) or np.any(values <= 0):
        raise ValueError(f"Expected three positive supercell repeats, got {tuple(repeats)!r}.")
    return values


def build_supercell(structure: CrystalStructure, repeats: Sequence[int]) -> CrystalStructure:
    repeats_array = _as_repeats(repeats)
    cell = np.asarray(structure.cell, dtype=float).copy()
    for axis in range(3):
        cell[axis] *= int(repeats_array[axis])

    species: list[str] = []
    positions: list[np.ndarray] = []
    for offset in np.ndindex(tuple(int(x) for x in repeats_array)):
        shift = np.asarray(offset, dtype=float)
        for atom_species, atom_position in zip(structure.species, structure.frac_positions):
            species.append(atom_species)
            positions.append((atom_position + shift) / repeats_array)
    return CrystalStructure(cell=cell, species=tuple(species), frac_positions=np.asarray(positions, dtype=float))


def apply_point_defect(structure: CrystalStructure, defect: PointDefect) -> CrystalStructure:
    kind = defect.kind.strip().lower()
    species = list(structure.species)
    positions = [row.copy() for row in np.asarray(structure.frac_positions, dtype=float)]

    if kind == "vacancy":
        if defect.anchor is None:
            raise ValueError("Vacancy defects require an anchor atom index.")
        if species[int(defect.anchor)] != defect.species:
            raise ValueError(
                f"Vacancy species mismatch at atom {defect.anchor}: "
                f"expected {defect.species!r}, found {species[int(defect.anchor)]!r}."
            )
        del species[int(defect.anchor)]
        del positions[int(defect.anchor)]
    elif kind == "substitution":
        if defect.anchor is None or defect.replacement_species is None:
            raise ValueError("Substitution defects require anchor and replacement_species.")
        if species[int(defect.anchor)] != defect.species:
            raise ValueError(
                f"Substitution species mismatch at atom {defect.anchor}: "
                f"expected {defect.species!r}, found {species[int(defect.anchor)]!r}."
            )
        species[int(defect.anchor)] = str(defect.replacement_species)
    elif kind == "interstitial":
        if defect.position is None:
            raise ValueError("Interstitial defects require a fractional position.")
        species.append(str(defect.species))
        positions.append(np.mod(np.asarray(defect.position, dtype=float), 1.0))
    else:
        raise ValueError("PointDefect.kind must be 'vacancy', 'substitution', or 'interstitial'.")

    return CrystalStructure(
        cell=structure.cell.copy(),
        species=tuple(species),
        frac_positions=np.asarray(positions, dtype=float),
    )

