from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np


Translation = tuple[int, int, int]


def _translation_key(value: Sequence[int]) -> Translation:
    if len(value) != 3:
        raise ValueError(f"Translations must have length 3, got {tuple(value)!r}.")
    return (int(value[0]), int(value[1]), int(value[2]))


@dataclass(frozen=True)
class Orbital:
    """One local orbital in a tight-binding model.

    ``atom_index`` links the orbital to an atom in the corresponding
    ``CrystalStructure``.  ``frac_position`` is stored in the model cell.
    """

    atom_index: int
    frac_position: tuple[float, float, float]
    label: str = ""


@dataclass
class TightBindingModel:
    """Real-space tight-binding Hamiltonian in a labelled local basis."""

    cell: np.ndarray
    orbitals: tuple[Orbital, ...]
    hoppings: dict[Translation, np.ndarray]

    def __post_init__(self) -> None:
        self.cell = np.asarray(self.cell, dtype=float)
        if self.cell.shape != (3, 3):
            raise ValueError("cell must have shape (3, 3).")
        self.orbitals = tuple(self.orbitals)
        norb = len(self.orbitals)
        normalized: dict[Translation, np.ndarray] = {}
        for key, value in self.hoppings.items():
            matrix = np.asarray(value, dtype=np.complex128)
            if matrix.shape != (norb, norb):
                raise ValueError(
                    f"Hopping {key!r} has shape {matrix.shape}; expected {(norb, norb)}."
                )
            normalized[_translation_key(key)] = matrix
        if not normalized:
            normalized[(0, 0, 0)] = np.zeros((norb, norb), dtype=np.complex128)
        self.hoppings = normalized

    @property
    def orbital_count(self) -> int:
        return len(self.orbitals)

    @property
    def orbital_positions_frac(self) -> np.ndarray:
        return np.asarray([orb.frac_position for orb in self.orbitals], dtype=float)

    def atom_orbital_groups(self, atom_count: int | None = None) -> list[np.ndarray]:
        if atom_count is None:
            atom_count = max((orb.atom_index for orb in self.orbitals), default=-1) + 1
        groups: list[list[int]] = [[] for _ in range(int(atom_count))]
        for index, orbital in enumerate(self.orbitals):
            if orbital.atom_index < 0 or orbital.atom_index >= atom_count:
                raise ValueError(
                    f"Orbital {index} refers to atom_index={orbital.atom_index}, "
                    f"outside atom_count={atom_count}."
                )
            groups[orbital.atom_index].append(index)
        return [np.asarray(group, dtype=int) for group in groups]

    def block(self, translation: Sequence[int]) -> np.ndarray:
        key = _translation_key(translation)
        return self.hoppings.get(
            key,
            np.zeros((self.orbital_count, self.orbital_count), dtype=np.complex128),
        )

    def with_chemical_potential(self, mu_ev: float) -> TightBindingModel:
        hoppings = {key: value.copy() for key, value in self.hoppings.items()}
        hoppings[(0, 0, 0)] = hoppings.get(
            (0, 0, 0),
            np.zeros((self.orbital_count, self.orbital_count), dtype=np.complex128),
        ) - float(mu_ev) * np.eye(self.orbital_count, dtype=np.complex128)
        return TightBindingModel(cell=self.cell.copy(), orbitals=self.orbitals, hoppings=hoppings)


def make_orbitals_for_atoms(
    atom_positions_frac: np.ndarray,
    orbital_counts: Mapping[int, int] | Sequence[int],
    *,
    orbital_labels: Mapping[int, Sequence[str]] | None = None,
) -> tuple[Orbital, ...]:
    positions = np.asarray(atom_positions_frac, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("atom_positions_frac must have shape (nat, 3).")

    orbitals: list[Orbital] = []
    for atom_index, position in enumerate(positions):
        if isinstance(orbital_counts, Mapping):
            count = int(orbital_counts.get(atom_index, 0))
        else:
            count = int(orbital_counts[atom_index])
        labels = None if orbital_labels is None else orbital_labels.get(atom_index)
        if labels is not None and len(labels) != count:
            raise ValueError(f"Atom {atom_index} has {count} orbitals but {len(labels)} labels.")
        for local_index in range(count):
            label = f"orb{local_index}" if labels is None else str(labels[local_index])
            orbitals.append(
                Orbital(
                    atom_index=int(atom_index),
                    frac_position=tuple(float(x) for x in np.mod(position, 1.0)),
                    label=label,
                )
            )
    return tuple(orbitals)


def make_atom_orbital_model(
    *,
    cell: np.ndarray,
    atom_positions_frac: np.ndarray,
    orbital_counts: Mapping[int, int] | Sequence[int],
    hoppings: Mapping[Sequence[int], np.ndarray],
    orbital_labels: Mapping[int, Sequence[str]] | None = None,
) -> TightBindingModel:
    """Build a labelled model when orbitals are grouped by atom."""

    return TightBindingModel(
        cell=np.asarray(cell, dtype=float),
        orbitals=make_orbitals_for_atoms(
            atom_positions_frac,
            orbital_counts,
            orbital_labels=orbital_labels,
        ),
        hoppings={_translation_key(key): np.asarray(value, dtype=np.complex128) for key, value in hoppings.items()},
    )


def complete_hermitian_hoppings(
    hoppings: Mapping[Sequence[int], np.ndarray],
) -> dict[Translation, np.ndarray]:
    """Return a hopping dictionary containing Hermitian reverse translations."""

    completed: dict[Translation, np.ndarray] = {}
    for key, value in hoppings.items():
        t_key = _translation_key(key)
        matrix = np.asarray(value, dtype=np.complex128)
        completed[t_key] = completed.get(t_key, np.zeros_like(matrix)) + matrix
        reverse = (-t_key[0], -t_key[1], -t_key[2])
        completed[reverse] = completed.get(reverse, np.zeros_like(matrix.T)) + matrix.conjugate().T
    return completed


def ensure_square_matrix(matrix: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.complex128)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError(f"{name} must be a square matrix, got shape {array.shape}.")
    return array

