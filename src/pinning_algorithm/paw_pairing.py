from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Sequence

import numpy as np

from .paw_aug_integrals import (
    lm_slot_metadata,
    radial_simpson_weights_log_grid,
    tensor_product_sphere_quadrature,
    vasp_real_spherical_harmonics,
)
from .paw_potcar_radial import PawRadialDataset


BOHR_TO_ANGSTROM = 0.529177210903


class PawPairingError(ValueError):
    pass


@dataclass(frozen=True)
class PawSpeciesOperatorQuadrature:
    """Quadrature representation of one species' PAW one-centre operator.

    The POTCAR radial grid and radial functions are in atomic units. The
    relative coordinates exposed to a real-space field evaluator are converted
    to Angstrom, while the radial integration remains in the native POTCAR
    units so that a constant operator reproduces QION.
    """

    species: str
    relative_coordinates_angstrom: np.ndarray
    pseudo_weighted_basis: np.ndarray
    delta_weighted_basis: np.ndarray
    projector_l: np.ndarray
    slot_channels: np.ndarray
    slot_l: np.ndarray
    slot_m_index: np.ndarray
    n_mu: int
    n_phi: int

    @property
    def npoints(self) -> int:
        return int(self.relative_coordinates_angstrom.shape[0])

    @property
    def nslots(self) -> int:
        return int(self.pseudo_weighted_basis.shape[1])

    def operator_matrix(self, values: np.ndarray) -> np.ndarray:
        """Return ``<phi|f|phi>-<phi_tilde|f|phi_tilde>`` in lm slots."""

        field = np.asarray(values, dtype=np.complex128)
        if field.shape != (self.npoints,):
            raise PawPairingError(
                f"Operator values must have shape ({self.npoints},), got {field.shape}."
            )
        if not np.all(np.isfinite(field)):
            raise PawPairingError("Operator values contain non-finite entries.")

        pseudo = self.pseudo_weighted_basis
        delta = self.delta_weighted_basis
        cross = pseudo.T @ (field[:, None] * delta)
        correction = cross + cross.T + delta.T @ (field[:, None] * delta)
        return np.asarray(0.5 * (correction + correction.T), dtype=np.complex128)

    def evaluate(self, center_angstrom: np.ndarray, field: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        center = np.asarray(center_angstrom, dtype=float)
        if center.shape != (3,):
            raise PawPairingError(f"Center must have shape (3,), got {center.shape}.")
        coordinates = center[None, :] + self.relative_coordinates_angstrom
        return self.operator_matrix(field(coordinates))

    def summary(self) -> dict[str, object]:
        return {
            "species": self.species,
            "npoints": int(self.npoints),
            "nslots": int(self.nslots),
            "n_mu": int(self.n_mu),
            "n_phi": int(self.n_phi),
            "radial_units": "bohr",
            "field_coordinate_units": "angstrom",
            "relative_radius_max_angstrom": float(
                np.max(np.linalg.norm(self.relative_coordinates_angstrom, axis=1))
            ),
            "projector_l": [int(value) for value in self.projector_l],
        }


def build_species_operator_quadrature(
    dataset: PawRadialDataset,
    *,
    n_mu: int = 8,
    n_phi: int = 16,
) -> PawSpeciesOperatorQuadrature:
    angular = tensor_product_sphere_quadrature(n_mu=int(n_mu), n_phi=int(n_phi))
    radial_weights = radial_simpson_weights_log_grid(dataset.radial_grid)
    if np.any(radial_weights < 0.0):
        raise PawPairingError("PAW radial quadrature contains negative weights.")

    slots = lm_slot_metadata(dataset.projector_l)
    slot_channels = np.asarray([slot.channel for slot in slots], dtype=np.int64)
    slot_l = np.asarray([slot.l for slot in slots], dtype=np.int64)
    slot_m = np.asarray([slot.m_index for slot in slots], dtype=np.int64)
    lmax = int(np.max(slot_l)) if slot_l.size else 0
    ylm = vasp_real_spherical_harmonics(lmax, angular.directions)
    angular_by_slot = np.column_stack(
        [ylm[:, int(l_value) ** 2 + int(m_index)] for l_value, m_index in zip(slot_l, slot_m)]
    )

    radial_count = int(dataset.radial_grid.size)
    angular_count = int(angular.directions.shape[0])
    nslots = int(slot_channels.size)
    pseudo = np.empty((radial_count, angular_count, nslots), dtype=np.float64)
    delta = np.empty_like(pseudo)
    for radial_index in range(radial_count):
        pseudo[radial_index] = angular_by_slot * dataset.wps[radial_index, slot_channels][None, :]
        delta[radial_index] = angular_by_slot * dataset.delta_w[radial_index, slot_channels][None, :]

    weights = radial_weights[:, None] * angular.weights[None, :]
    sqrt_weights = np.sqrt(weights)[:, :, None]
    pseudo *= sqrt_weights
    delta *= sqrt_weights

    relative = (
        dataset.radial_grid[:, None, None]
        * angular.directions[None, :, :]
        * BOHR_TO_ANGSTROM
    )
    return PawSpeciesOperatorQuadrature(
        species=dataset.species,
        relative_coordinates_angstrom=np.asarray(relative.reshape(-1, 3), dtype=np.float64),
        pseudo_weighted_basis=np.asarray(pseudo.reshape(-1, nslots), dtype=np.float64),
        delta_weighted_basis=np.asarray(delta.reshape(-1, nslots), dtype=np.float64),
        projector_l=np.asarray(dataset.projector_l, dtype=np.int64),
        slot_channels=slot_channels,
        slot_l=slot_l,
        slot_m_index=slot_m,
        n_mu=int(n_mu),
        n_phi=int(n_phi),
    )


def centered_bvk_translations(mp_grid: Sequence[int]) -> np.ndarray:
    grid = np.asarray(mp_grid, dtype=np.int64)
    if grid.shape != (3,) or np.any(grid <= 0):
        raise PawPairingError(f"mp_grid must contain three positive integers, got {grid}.")
    axes = [np.arange(-(int(n) // 2), int(n) - int(n) // 2, dtype=np.int64) for n in grid]
    return np.asarray(list(product(*axes)), dtype=np.int64)


def bvk_phase_matrix(kpoints_lattice: np.ndarray, translations: np.ndarray) -> np.ndarray:
    kpoints = np.asarray(kpoints_lattice, dtype=float)
    cells = np.asarray(translations, dtype=float)
    if kpoints.ndim != 2 or kpoints.shape[0] != 3:
        raise PawPairingError(f"kpoints_lattice must have shape (3, nk), got {kpoints.shape}.")
    if cells.ndim != 2 or cells.shape[1] != 3:
        raise PawPairingError(f"translations must have shape (nt, 3), got {cells.shape}.")
    return np.exp(2.0j * np.pi * (cells @ kpoints))


def bvk_phase_unitarity_error(kpoints_lattice: np.ndarray, translations: np.ndarray) -> float:
    phase = bvk_phase_matrix(kpoints_lattice, translations)
    if phase.shape[0] != phase.shape[1]:
        raise PawPairingError(
            f"BvK phase matrix must be square, got translations x kpoints = {phase.shape}."
        )
    identity = np.eye(phase.shape[1], dtype=np.complex128)
    return float(np.max(np.abs(phase.conjugate().T @ phase / phase.shape[0] - identity)))


def project_bloch_projectors_to_bvk_wannier(
    *,
    cproj_by_k: Sequence[np.ndarray],
    included_bands_by_k: Sequence[np.ndarray],
    combined_coefficients_by_k: Sequence[np.ndarray],
    kpoints_lattice: np.ndarray,
    translations: np.ndarray,
) -> np.ndarray:
    """Transform Bloch PAW projector coefficients into translated Wannier coefficients."""

    nk = len(cproj_by_k)
    if nk == 0 or len(included_bands_by_k) != nk or len(combined_coefficients_by_k) != nk:
        raise PawPairingError("CPROJ, included-band, and Wannier-coefficient lists must have equal nonzero length.")
    phase = bvk_phase_matrix(kpoints_lattice, translations)
    if phase.shape[1] != nk:
        raise PawPairingError(f"Phase matrix has {phase.shape[1]} k points, but inputs contain {nk}.")

    first_cproj = np.asarray(cproj_by_k[0])
    first_combined = np.asarray(combined_coefficients_by_k[0])
    if first_cproj.ndim != 2 or first_combined.ndim != 2:
        raise PawPairingError("CPROJ and combined Wannier coefficients must be matrices.")
    npro = int(first_cproj.shape[0])
    nwann = int(first_combined.shape[1])
    output = np.zeros((phase.shape[0], npro, nwann), dtype=np.complex128)

    for k_index, (cproj_raw, included_raw, combined_raw) in enumerate(
        zip(cproj_by_k, included_bands_by_k, combined_coefficients_by_k)
    ):
        cproj = np.asarray(cproj_raw, dtype=np.complex128)
        included = np.asarray(included_raw, dtype=np.int64)
        combined = np.asarray(combined_raw, dtype=np.complex128)
        if cproj.ndim != 2 or cproj.shape[0] != npro:
            raise PawPairingError(f"k={k_index + 1}: inconsistent CPROJ shape {cproj.shape}.")
        if combined.shape != (included.size, nwann):
            raise PawPairingError(
                f"k={k_index + 1}: combined coefficients {combined.shape} do not match "
                f"included bands ({included.size}, {nwann})."
            )
        if np.any(included < 0) or np.any(included >= cproj.shape[1]):
            raise PawPairingError(f"k={k_index + 1}: included band index is outside CPROJ.")
        projected = cproj[:, included] @ combined
        for translation_index in range(phase.shape[0]):
            output[translation_index] += phase[translation_index, k_index] * projected / float(nk)
    return output


@dataclass(frozen=True)
class PawBvkAugmentationResult:
    norm_augmentation: np.ndarray
    pairing_augmentation: np.ndarray
    local_operator_matrices: tuple[tuple[tuple[np.ndarray, ...], ...], ...]


def compute_bvk_paw_augmentations(
    *,
    projectors_bvk: np.ndarray,
    translations: np.ndarray,
    lattice_angstrom: np.ndarray,
    atom_positions_direct: np.ndarray,
    atom_blocks: Sequence[dict[str, object]],
    q_lm: np.ndarray,
    species_quadratures: Sequence[PawSpeciesOperatorQuadrature],
    fields: Sequence[Callable[[np.ndarray], np.ndarray]],
) -> PawBvkAugmentationResult:
    """Compute PAW norm and pairing augmentation in a BvK Wannier basis."""

    projectors = np.asarray(projectors_bvk, dtype=np.complex128)
    cells = np.asarray(translations, dtype=np.int64)
    lattice = np.asarray(lattice_angstrom, dtype=float)
    positions = np.asarray(atom_positions_direct, dtype=float)
    q = np.asarray(q_lm, dtype=np.complex128)
    if projectors.ndim != 3:
        raise PawPairingError(f"projectors_bvk must have shape (nt,npro,nwann), got {projectors.shape}.")
    if cells.shape != (projectors.shape[0], 3):
        raise PawPairingError("Translation count does not match BvK projector coefficients.")
    if lattice.shape != (3, 3) or positions.shape != (len(atom_blocks), 3):
        raise PawPairingError("Lattice, atom positions, and atom blocks are inconsistent.")
    if q.shape != (projectors.shape[1], projectors.shape[1]):
        raise PawPairingError("QION lm matrix does not match the projector dimension.")
    if not fields:
        raise PawPairingError("At least one pairing field is required.")

    nwann = int(projectors.shape[2])
    norm = np.zeros((nwann, nwann), dtype=np.complex128)
    pairing = np.zeros((len(fields), nwann, nwann), dtype=np.complex128)
    saved_local: list[tuple[np.ndarray, ...]] = []

    for translation_index, translation in enumerate(cells):
        p = projectors[translation_index]
        left = p.conjugate().T

        norm_applied = np.empty_like(p)
        for block in atom_blocks:
            start = int(block["q_lm_start"])
            stop = int(block["q_lm_stop"])
            norm_applied[start:stop] = q[start:stop, start:stop] @ p[start:stop]
        norm += left @ norm_applied

        translated_centers = (positions + translation[None, :]) @ lattice
        translation_local: list[tuple[np.ndarray, ...]] = []
        for field_index, field in enumerate(fields):
            pairing_applied = np.empty_like(p)
            local_blocks: list[np.ndarray] = []
            for atom_index, block in enumerate(atom_blocks):
                species_index = int(block["species_index"])
                start = int(block["q_lm_start"])
                stop = int(block["q_lm_stop"])
                local = species_quadratures[species_index].evaluate(
                    translated_centers[atom_index], field
                )
                if local.shape != (stop - start, stop - start):
                    raise PawPairingError(
                        f"Atom {atom_index}: local operator shape {local.shape} does not match slots {stop - start}."
                    )
                pairing_applied[start:stop] = local @ p[start:stop].conjugate()
                local_blocks.append(local)
            pairing[field_index] += left @ pairing_applied
            translation_local.append(tuple(local_blocks))
        saved_local.append(tuple(translation_local))

    norm = np.asarray(0.5 * (norm + norm.conjugate().T), dtype=np.complex128)
    pairing = np.asarray(0.5 * (pairing + pairing.transpose(0, 2, 1)), dtype=np.complex128)
    return PawBvkAugmentationResult(
        norm_augmentation=norm,
        pairing_augmentation=pairing,
        local_operator_matrices=tuple(saved_local),
    )
