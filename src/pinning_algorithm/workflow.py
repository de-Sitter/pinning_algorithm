from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from .bdg import BdGFreeEnergy, PinningCycle, bdg_free_energy, cycle_from_free_energies


PairingBuilder = Callable[[str, np.ndarray], np.ndarray]


def compute_four_configuration_cycle(
    hamiltonians: Mapping[str, np.ndarray],
    pairing_builder: PairingBuilder,
    *,
    overlaps: Mapping[str, np.ndarray] | None = None,
    condensation_energies_ev: Mapping[str, float] | None = None,
) -> tuple[dict[str, BdGFreeEnergy], PinningCycle]:
    """Run the BdG part of the automated pinning workflow.

    ``hamiltonians`` must contain ``pinned_vortex``, ``pinned_no_vortex``,
    ``reference_vortex``, and ``reference_no_vortex``.  The pairing builder
    receives the case name and H0 matrix and returns the case-specific pairing
    matrix in the same basis.
    """

    results: dict[str, BdGFreeEnergy] = {}
    for case_name, h0 in hamiltonians.items():
        h0_array = np.asarray(h0, dtype=np.complex128)
        results[case_name] = bdg_free_energy(
            h0_array,
            pairing_builder(case_name, h0_array),
            overlap=None if overlaps is None else overlaps.get(case_name),
            condensation_energy_ev=0.0 if condensation_energies_ev is None else condensation_energies_ev.get(case_name, 0.0),
        )
    return results, cycle_from_free_energies(results)

