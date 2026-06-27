from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.sparse import csr_matrix

from .defects import AtomKey, DefectPatch


CleanAtomKey = tuple[int, int, int]
CrossOverlapKey = tuple[AtomKey, CleanAtomKey]


@dataclass
class FiniteBasis:
    """Finite particle basis used by both H0 and overlap builders."""

    orbital_labels: list[dict[str, Any]]
    orbital_positions_2d: np.ndarray
    patch_active_orbitals: dict[AtomKey, np.ndarray]
    clean_active_orbitals: dict[CleanAtomKey, np.ndarray]
    clean_orbital_to_active: dict[tuple[int, int, int], int]
    defect_orbital_to_active: dict[int, int]
    n_particle_dim: int


@dataclass
class FiniteHamiltonian:
    h0: csr_matrix
    basis: FiniteBasis
    summary: dict[str, Any]

    @property
    def orbital_positions_2d(self) -> np.ndarray:
        return self.basis.orbital_positions_2d

    @property
    def orbital_labels(self) -> list[dict[str, Any]]:
        return self.basis.orbital_labels


@dataclass
class FiniteOverlap:
    s: csr_matrix
    basis: FiniteBasis
    summary: dict[str, Any]

    @property
    def orbital_positions_2d(self) -> np.ndarray:
        return self.basis.orbital_positions_2d

    @property
    def orbital_labels(self) -> list[dict[str, Any]]:
        return self.basis.orbital_labels


def _as_lattice_shape(lattice_shape: Sequence[int]) -> tuple[int, int]:
    if len(lattice_shape) != 2:
        raise ValueError("lattice_shape must contain two in-plane dimensions.")
    nx, ny = int(lattice_shape[0]), int(lattice_shape[1])
    if nx <= 0 or ny <= 0:
        raise ValueError("lattice_shape values must be positive.")
    return nx, ny


def _as_patch_origin(patch_origin_cells: Sequence[int], lattice_shape: tuple[int, int]) -> tuple[int, int]:
    if len(patch_origin_cells) != 2:
        raise ValueError("patch_origin_cells must contain two in-plane coordinates.")
    origin = (int(patch_origin_cells[0]), int(patch_origin_cells[1]))
    if origin[0] < 0 or origin[0] >= lattice_shape[0] or origin[1] < 0 or origin[1] >= lattice_shape[1]:
        raise ValueError(f"patch_origin_cells={origin!r} is outside lattice_shape={lattice_shape!r}.")
    return origin


def _orbital_xy(cell: np.ndarray, frac_position: tuple[float, float, float], cell_xy: tuple[int, int]) -> np.ndarray:
    shifted = np.asarray(frac_position, dtype=float).copy()
    shifted[0] += int(cell_xy[0])
    shifted[1] += int(cell_xy[1])
    cart = shifted @ np.asarray(cell, dtype=float)
    return cart[:2]


def _build_finite_basis(
    patch: DefectPatch,
    lattice_shape: Sequence[int],
    patch_origin_cells: Sequence[int],
) -> FiniteBasis:
    shape = _as_lattice_shape(lattice_shape)
    origin = _as_patch_origin(patch_origin_cells, shape)
    clean_groups = patch.clean_model.atom_orbital_groups(patch.clean_structure.atom_count)

    labels: list[dict[str, Any]] = []
    positions: list[np.ndarray] = []
    patch_active: dict[AtomKey, np.ndarray] = {}
    clean_active: dict[CleanAtomKey, np.ndarray] = {}
    clean_orbital_to_active: dict[tuple[int, int, int], int] = {}
    defect_orbital_to_active: dict[int, int] = {}

    def append_orbital(
        *,
        cell_xy: tuple[int, int],
        atom_key: AtomKey,
        clean_atom_index: int | None,
        defect_atom_index: int | None,
        source: str,
        model_orbital_index: int,
        frac_position: tuple[float, float, float],
        label: str,
    ) -> int:
        active_index = len(labels)
        labels.append(
            {
                "basis_index": active_index,
                "cell": tuple(int(x) for x in cell_xy),
                "atom_key": atom_key,
                "clean_atom_index": clean_atom_index,
                "defect_atom_index": defect_atom_index,
                "source": source,
                "model_orbital_index": int(model_orbital_index),
                "orbital_label": label,
            }
        )
        positions.append(_orbital_xy(patch.clean_model.cell, frac_position, cell_xy))
        return active_index

    for ix in range(shape[0]):
        for iy in range(shape[1]):
            cell_xy = (ix, iy)
            if cell_xy == origin:
                for atom_key in patch.patch_atom_order:
                    patch_atom = patch.patch_atoms[atom_key]
                    active_indices: list[int] = []
                    for defect_orbital_index in patch_atom.defect_orbitals:
                        orbital = patch.defect_model.orbitals[defect_orbital_index]
                        active = append_orbital(
                            cell_xy=cell_xy,
                            atom_key=atom_key,
                            clean_atom_index=patch_atom.clean_atom_index,
                            defect_atom_index=patch_atom.defect_atom_index,
                            source=patch_atom.source,
                            model_orbital_index=defect_orbital_index,
                            frac_position=orbital.frac_position,
                            label=orbital.label,
                        )
                        active_indices.append(active)
                        defect_orbital_to_active[int(defect_orbital_index)] = active
                    patch_active[atom_key] = np.asarray(active_indices, dtype=int)

                    if (
                        patch_atom.clean_atom_index is not None
                        and len(patch_atom.clean_orbitals) == len(patch_atom.defect_orbitals)
                    ):
                        clean_active[(ix, iy, int(patch_atom.clean_atom_index))] = np.asarray(active_indices, dtype=int)
                        for clean_orbital_index, active in zip(
                            patch_atom.clean_orbitals,
                            active_indices,
                        ):
                            clean_orbital_to_active[(ix, iy, int(clean_orbital_index))] = int(active)
            else:
                for clean_atom_index, clean_orbitals in enumerate(clean_groups):
                    active_indices = []
                    for clean_orbital_index in clean_orbitals:
                        orbital = patch.clean_model.orbitals[int(clean_orbital_index)]
                        active = append_orbital(
                            cell_xy=cell_xy,
                            atom_key=int(clean_atom_index),
                            clean_atom_index=int(clean_atom_index),
                            defect_atom_index=None,
                            source="clean",
                            model_orbital_index=int(clean_orbital_index),
                            frac_position=orbital.frac_position,
                            label=orbital.label,
                        )
                        active_indices.append(active)
                        clean_orbital_to_active[(ix, iy, int(clean_orbital_index))] = int(active)
                    clean_active[(ix, iy, int(clean_atom_index))] = np.asarray(active_indices, dtype=int)

    return FiniteBasis(
        orbital_labels=labels,
        orbital_positions_2d=np.asarray(positions, dtype=float),
        patch_active_orbitals=patch_active,
        clean_active_orbitals=clean_active,
        clean_orbital_to_active=clean_orbital_to_active,
        defect_orbital_to_active=defect_orbital_to_active,
        n_particle_dim=len(labels),
    )


def build_finite_hamiltonian(
    patch: DefectPatch,
    lattice_shape: Sequence[int],
    *,
    patch_origin_cells: Sequence[int] = (0, 0),
    chemical_potential_ev: float = 0.0,
) -> FiniteHamiltonian:
    """Build the finite normal-state Hamiltonian with one defect patch.

    The clean model fills the background.  The defect model replaces the
    internal patch block, including vacancies, substitutions, interstitials,
    and changed orbital counts.  Clean boundary hoppings are retained when a
    matched patch atom has the same number of orbitals as the clean atom.
    """

    shape = _as_lattice_shape(lattice_shape)
    origin = _as_patch_origin(patch_origin_cells, shape)
    basis = _build_finite_basis(patch, shape, origin)
    h0 = np.zeros((basis.n_particle_dim, basis.n_particle_dim), dtype=np.complex128)

    for translation, block in patch.clean_model.hoppings.items():
        dx, dy, dz = translation
        if dz != 0:
            continue
        for ix in range(shape[0]):
            for iy in range(shape[1]):
                tx, ty = ix + dx, iy + dy
                if tx < 0 or tx >= shape[0] or ty < 0 or ty >= shape[1]:
                    continue
                for row_clean in range(patch.clean_model.orbital_count):
                    row_active = basis.clean_orbital_to_active.get((ix, iy, row_clean))
                    if row_active is None:
                        continue
                    for col_clean in range(patch.clean_model.orbital_count):
                        col_active = basis.clean_orbital_to_active.get((tx, ty, col_clean))
                        if col_active is not None:
                            h0[row_active, col_active] += block[row_clean, col_clean]

    defect_onsite = patch.defect_model.block((0, 0, 0))
    for row_defect, row_active in basis.defect_orbital_to_active.items():
        for col_defect, col_active in basis.defect_orbital_to_active.items():
            h0[row_active, col_active] = defect_onsite[row_defect, col_defect]

    if chemical_potential_ev:
        h0 -= float(chemical_potential_ev) * np.eye(basis.n_particle_dim, dtype=np.complex128)

    h0 = 0.5 * (h0 + h0.conjugate().T)
    summary = dict(patch.summary)
    summary.update(
        {
            "lattice_shape": shape,
            "patch_origin_cells": origin,
            "n_particle_dim": basis.n_particle_dim,
            "chemical_potential_ev": float(chemical_potential_ev),
        }
    )
    return FiniteHamiltonian(h0=csr_matrix(h0), basis=basis, summary=summary)


def build_finite_overlap(
    patch: DefectPatch,
    lattice_shape: Sequence[int],
    *,
    patch_origin_cells: Sequence[int] = (0, 0),
    cross_overlap_blocks: Mapping[CrossOverlapKey, np.ndarray] | None = None,
) -> FiniteOverlap:
    """Build the generalized finite-basis overlap matrix.

    The default is identity.  Cross-overlap blocks install PAW-corrected
    defect-to-clean metric blocks around the patch using keys
    ``(patch_atom_key, (dx, dy, clean_atom_index))``.
    """

    shape = _as_lattice_shape(lattice_shape)
    origin = _as_patch_origin(patch_origin_cells, shape)
    basis = _build_finite_basis(patch, shape, origin)
    overlap = np.eye(basis.n_particle_dim, dtype=np.complex128)
    installed = 0

    for key, block in (cross_overlap_blocks or {}).items():
        patch_atom_key, clean_relative_key = key
        dx, dy, clean_atom_index = clean_relative_key
        clean_cell = (origin[0] + int(dx), origin[1] + int(dy), int(clean_atom_index))
        patch_indices = basis.patch_active_orbitals.get(patch_atom_key)
        clean_indices = basis.clean_active_orbitals.get(clean_cell)
        if patch_indices is None:
            raise ValueError(f"Unknown patch atom key {patch_atom_key!r}.")
        if clean_indices is None:
            raise ValueError(f"Unknown clean overlap target {clean_cell!r}.")
        block_array = np.asarray(block, dtype=np.complex128)
        expected_shape = (len(patch_indices), len(clean_indices))
        if block_array.shape != expected_shape:
            raise ValueError(
                f"Overlap block shape mismatch for {key!r}: "
                f"got {block_array.shape}, expected {expected_shape}."
            )
        overlap[np.ix_(patch_indices, clean_indices)] = block_array
        overlap[np.ix_(clean_indices, patch_indices)] = block_array.conjugate().T
        installed += 1

    overlap = 0.5 * (overlap + overlap.conjugate().T)
    summary = dict(patch.summary)
    summary.update(
        {
            "lattice_shape": shape,
            "patch_origin_cells": origin,
            "n_particle_dim": basis.n_particle_dim,
            "installed_cross_overlap_block_count": installed,
        }
    )
    return FiniteOverlap(s=csr_matrix(overlap), basis=basis, summary=summary)

