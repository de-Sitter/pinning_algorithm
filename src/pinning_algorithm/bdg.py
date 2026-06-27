from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy import linalg

from .validation import assert_hermitian, assert_positive_definite, assert_square, hermitian_part


@dataclass(frozen=True)
class BdGFreeEnergy:
    eigenvalues: np.ndarray
    quasiparticle_energy_ev: float
    condensation_energy_ev: float
    total_free_energy_ev: float


@dataclass(frozen=True)
class PinningCycle:
    pinned_delta_ev: float
    reference_delta_ev: float
    pinning_energy_ev: float

    @property
    def pinning_energy_mev(self) -> float:
        return 1000.0 * self.pinning_energy_ev


def build_bdg_hamiltonian(normal_h0: np.ndarray, pairing_delta: np.ndarray) -> np.ndarray:
    """Build the one-block spin-singlet BdG matrix."""

    h0 = assert_hermitian(normal_h0, "normal_h0")
    delta = assert_square(pairing_delta, "pairing_delta")
    if delta.shape != h0.shape:
        raise ValueError(f"pairing_delta shape {delta.shape} does not match H0 shape {h0.shape}.")
    upper = np.hstack([h0, delta])
    lower = np.hstack([delta.conjugate().T, -h0.conjugate()])
    return hermitian_part(np.vstack([upper, lower]))


def _nambu_overlap(overlap: np.ndarray) -> np.ndarray:
    s = assert_positive_definite(overlap, "overlap")
    zeros = np.zeros_like(s)
    return np.vstack([np.hstack([s, zeros]), np.hstack([zeros, s.conjugate()])])


def bdg_free_energy(
    normal_h0: np.ndarray,
    pairing_delta: np.ndarray,
    *,
    overlap: np.ndarray | None = None,
    condensation_energy_ev: float = 0.0,
) -> BdGFreeEnergy:
    """Evaluate ``-0.5 Tr |H_BdG| + E_cond``.

    If ``overlap`` is supplied, the BdG spectrum is solved as a generalized
    Hermitian problem with Nambu metric ``diag(S, S*)``.
    """

    bdg = build_bdg_hamiltonian(normal_h0, pairing_delta)
    if overlap is None:
        eigenvalues = linalg.eigvalsh(bdg)
    else:
        eigenvalues = linalg.eigvalsh(bdg, _nambu_overlap(overlap))
    qp_energy = float(-0.5 * np.sum(np.abs(eigenvalues)))
    total = qp_energy + float(condensation_energy_ev)
    return BdGFreeEnergy(
        eigenvalues=np.asarray(eigenvalues, dtype=float),
        quasiparticle_energy_ev=qp_energy,
        condensation_energy_ev=float(condensation_energy_ev),
        total_free_energy_ev=total,
    )


def pinning_energy_cycle(
    *,
    pinned_vortex_ev: float,
    pinned_no_vortex_ev: float,
    reference_vortex_ev: float,
    reference_no_vortex_ev: float,
) -> PinningCycle:
    """Four-configuration thermodynamic cycle for vortex pinning."""

    pinned_delta = float(pinned_vortex_ev) - float(pinned_no_vortex_ev)
    reference_delta = float(reference_vortex_ev) - float(reference_no_vortex_ev)
    return PinningCycle(
        pinned_delta_ev=pinned_delta,
        reference_delta_ev=reference_delta,
        pinning_energy_ev=pinned_delta - reference_delta,
    )


def cycle_from_free_energies(results: Mapping[str, BdGFreeEnergy]) -> PinningCycle:
    required = {"pinned_vortex", "pinned_no_vortex", "reference_vortex", "reference_no_vortex"}
    missing = required.difference(results)
    if missing:
        raise ValueError(f"Missing free-energy cases: {sorted(missing)}.")
    return pinning_energy_cycle(
        pinned_vortex_ev=results["pinned_vortex"].total_free_energy_ev,
        pinned_no_vortex_ev=results["pinned_no_vortex"].total_free_energy_ev,
        reference_vortex_ev=results["reference_vortex"].total_free_energy_ev,
        reference_no_vortex_ev=results["reference_no_vortex"].total_free_energy_ev,
    )

