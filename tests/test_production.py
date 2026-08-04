from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from pinning_algorithm.production import (
    ChemicalPotentialResult,
    CUTOFF_INCLUSION_TOLERANCE_EV,
    common_projected_cutoff_ev,
    evaluate_projected_free_energy,
    inv_g_from_clean_spectrum,
    select_normal_subspace,
    solve_chemical_potential,
    solve_generalized_normal_eigensystem,
)
from pinning_algorithm.production_runner import PAIRING_SCOPE, run_production_workflow


def _write_array(path: Path, value: np.ndarray) -> dict[str, str]:
    np.save(path, value)
    return {"path": path.name, "basis_id": "final-global-origin-basis"}


def _production_config(tmp_path: Path) -> Path:
    clean_spectrum = np.tile(np.linspace(-1.5, 1.5, 19), 4)
    np.save(tmp_path / "clean_spectrum.npy", clean_spectrum)
    origins = {}
    for index, label in enumerate(("origin_0_0", "origin_1_1", "origin_2_2", "origin_3_3")):
        diagonal = np.array([-0.92, -0.41, -0.08, 0.12, 0.53, 1.02])
        diagonal += 0.004 * index * np.array([1.0, -1.0, 0.5, -0.5, 0.2, -0.2])
        h0 = np.diag(diagonal).astype(np.complex128)
        h0[1, 2] = h0[2, 1] = 0.017
        overlap = np.eye(6, dtype=np.complex128)
        overlap[0, 1] = overlap[1, 0] = 0.025
        vortex = np.diag(np.full(6, 0.0055, dtype=np.complex128))
        no_vortex = np.diag(np.full(6, 0.0052, dtype=np.complex128))
        vortex[1, 2] = vortex[2, 1] = (index + 1) * 2.0e-4
        no_vortex[1, 2] = no_vortex[2, 1] = 0.5e-4
        origins[label] = {
            "hamiltonian": _write_array(tmp_path / f"{label}_h0.npy", h0),
            "overlap": _write_array(tmp_path / f"{label}_s.npy", overlap),
            "vortex_pairing": _write_array(tmp_path / f"{label}_dv.npy", vortex),
            "no_vortex_pairing": _write_array(tmp_path / f"{label}_dn.npy", no_vortex),
        }
    config = {
        "schema_version": "2.0",
        "system": "synthetic FeSe Fe-vacancy contract fixture",
        "method": {
            "target_count": 5,
            "target_occupied_per_spin": 3.1,
            "smearing_ev": 1.0e-4,
            "delta0_ev": 0.0055,
            "coupling_spectrum": {"path": "clean_spectrum.npy"},
            "coupling_normalization": int(clean_spectrum.size),
        },
        "provenance": {
            "localized_wannier_basis_orthonormal": True,
            "lowdin_applied": False,
            "paw_generalized_overlap": True,
            "paw_all_electron_pairing": True,
            "full_bvk_pairing_domain": True,
            "same_fixed_global_q_all_cases": True,
            "global_q_objective": "boundary_hamiltonian_mismatch_only",
            "delta_transform": "Q_dagger_Delta_Q_star",
            "pairing_scope": PAIRING_SCOPE,
        },
        "origins": origins,
        "observables": {
            "pinned_origin": "origin_3_3",
            "reference_origin": "origin_1_1",
            "near_origin": "origin_2_2",
            "near_distance_angstrom": 33.1,
            "line_length_angstrom": 5.5,
        },
    }
    path = tmp_path / "production.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def test_projected_free_energy_uses_common_subspace_and_projected_counterterm() -> None:
    h0 = np.diag([-0.6, -0.1, 0.2, 0.8]).astype(np.complex128)
    overlap = np.eye(4, dtype=np.complex128)
    eigensystem = solve_generalized_normal_eigensystem(h0, overlap)
    chemical = solve_chemical_potential(
        eigensystem.eigenvalues_ev,
        target_occupied_per_spin=2.1,
        smearing_ev=1.0e-3,
    )
    cutoff = common_projected_cutoff_ev(
        {"a": eigensystem.eigenvalues_ev, "b": eigensystem.eigenvalues_ev + 0.01},
        {"a": chemical.mu_ev, "b": chemical.mu_ev + 0.01},
        target_count=3,
    )
    selected = select_normal_subspace(eigensystem, chemical, cutoff_ev=cutoff)
    delta = np.array(
        [
            [0.005, 0.001, 0.0, 0.0],
            [0.001, 0.004, 0.0003j, 0.0],
            [0.0, 0.0003j, 0.006, 0.0002],
            [0.0, 0.0, 0.0002, 0.005],
        ],
        dtype=np.complex128,
    )
    inv_g = inv_g_from_clean_spectrum(
        np.linspace(-1.0, 1.0, 101),
        mu_ev=chemical.mu_ev,
        delta0_ev=0.0055,
        cutoff_ev=cutoff,
    )
    result = evaluate_projected_free_energy(selected, delta, inv_g_ev_inv=inv_g)

    assert result.selected_count == selected.count
    assert result.counterterm_energy_ev == pytest.approx(
        inv_g * result.projected_pairing_frobenius_sq_ev2
    )
    assert result.total_free_energy_ev == pytest.approx(
        result.quasiparticle_energy_ev + result.counterterm_energy_ev
    )
    assert result.particle_hole_max_abs_ev < 1.0e-12


def test_cutoff_inclusion_tolerance_keeps_roundoff_boundary_state() -> None:
    h0 = np.diag([-0.2, 0.0, 0.1 + 0.5 * CUTOFF_INCLUSION_TOLERANCE_EV])
    eigensystem = solve_generalized_normal_eigensystem(h0, np.eye(3))
    chemical = ChemicalPotentialResult(
        mu_ev=0.0,
        target_occupied_per_spin=1.0,
        occupation_check=1.0,
        residual=0.0,
        smearing_ev=1.0e-4,
    )
    selected = select_normal_subspace(eigensystem, chemical, cutoff_ev=0.1)
    assert selected.count == 2


def test_strict_production_runner_writes_four_origin_observables(tmp_path: Path) -> None:
    config = _production_config(tmp_path)
    output = tmp_path / "output"
    summary = run_production_workflow(config, output)

    assert summary["production_use_allowed"] is True
    assert summary["status"] == "passed"
    assert len(summary["origins"]) == 4
    assert np.isfinite(summary["observables"]["u_pinning_total_mev"])
    assert summary["observables"]["line_force_n_per_m"] >= 0.0
    assert (output / "summary.json").is_file()
    assert (output / "origin_free_energies.csv").is_file()
    assert len(list((output / "spectra").glob("*_eigenvalues_ev.npy"))) == 8
    on_disk = json.loads((output / "summary.json").read_text())
    assert on_disk["method"]["counterterm"] == "inv_g(Ec) * ||Delta_p||_F^2"


def test_production_runner_rejects_basis_mismatch(tmp_path: Path) -> None:
    config_path = _production_config(tmp_path)
    payload = yaml.safe_load(config_path.read_text())
    payload["origins"]["origin_0_0"]["vortex_pairing"]["basis_id"] = "wrong-basis"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False))

    with pytest.raises(ValueError, match="basis_id"):
        run_production_workflow(config_path, tmp_path / "output")
