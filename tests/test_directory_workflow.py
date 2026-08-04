from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from pinning_algorithm.cli import main as cli_main
from pinning_algorithm.workflow_runner import run_workflow


def _write_poscar(path: Path, species: list[str], counts: list[int], positions: list[list[float]]) -> None:
    lines = [
        "FeSe toy",
        "1.0",
        "3.77 0.0 0.0",
        "0.0 3.77 0.0",
        "0.0 0.0 5.52",
        " ".join(species),
        " ".join(str(count) for count in counts),
        "Direct",
    ]
    lines.extend(" ".join(f"{value:.10f}" for value in row) for row in positions)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_hr(path: Path, matrix: np.ndarray) -> None:
    norb = int(matrix.shape[0])
    lines = ["created by test", str(norb), "1", "1"]
    for row in range(norb):
        for col in range(norb):
            value = complex(matrix[row, col])
            lines.append(f"0 0 0 {row + 1} {col + 1} {value.real:.12f} {value.imag:.12f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_centres(path: Path, cell: np.ndarray, frac_positions: list[list[float]], counts: list[int]) -> None:
    rows = []
    for frac, count in zip(frac_positions, counts):
        cart = np.asarray(frac, dtype=float) @ cell
        for _ in range(count):
            rows.append(f"X {cart[0]:.10f} {cart[1]:.10f} {cart[2]:.10f}")
    path.write_text(f"{len(rows)}\ncentres\n" + "\n".join(rows) + "\n", encoding="utf-8")


def _prepare_case(root: Path) -> Path:
    cell = np.diag([3.77, 3.77, 5.52])
    clean_vasp = root / "clean_vasp"
    defect_vasp = root / "defect_vasp"
    clean_w90 = root / "clean_wannier"
    defect_w90 = root / "defect_wannier"
    for directory in (clean_vasp, defect_vasp, clean_w90, defect_w90):
        directory.mkdir(parents=True)

    clean_positions = [[0.0, 0.0, 0.5], [0.5, 0.5, 0.5], [0.0, 0.5, 0.735]]
    defect_positions = [[0.5, 0.5, 0.5], [0.0, 0.5, 0.735]]
    _write_poscar(clean_vasp / "POSCAR", ["Fe", "Se"], [2, 1], clean_positions)
    _write_poscar(defect_vasp / "POSCAR", ["Fe", "Se"], [1, 1], defect_positions)

    clean_h0 = np.diag([-0.08, -0.02, -0.08, -0.02, -0.50]).astype(np.complex128)
    clean_h0[0:2, 2:4] = 0.01 * np.eye(2)
    clean_h0[2:4, 0:2] = 0.01 * np.eye(2)
    defect_h0 = np.diag([-0.06, -0.01, -0.48]).astype(np.complex128)
    defect_h0[0:2, 2:3] = 0.015
    defect_h0[2:3, 0:2] = 0.015
    _write_hr(clean_w90 / "wannier90_hr.dat", clean_h0)
    _write_hr(defect_w90 / "wannier90_hr.dat", defect_h0)
    _write_centres(clean_w90 / "wannier90_centres.xyz", cell, clean_positions, [2, 2, 1])
    _write_centres(defect_w90 / "wannier90_centres.xyz", cell, defect_positions, [2, 1])

    config = {
        "system": "FeSe Fe vacancy directory test",
        "inputs": {
            "clean": {"vasp_dir": "clean_vasp", "wannier_dir": "clean_wannier", "seedname": "wannier90"},
            "defect": {"vasp_dir": "defect_vasp", "wannier_dir": "defect_wannier", "seedname": "wannier90"},
        },
        "orbital_map": {"Fe": ["d0", "d1"], "Se": ["p0"]},
        "defect": {"kind": "vacancy", "species": "Fe", "position_tolerance": 1.0e-5},
        "workflow": {
            "lattice_shape": [3, 1],
            "origins": {"pinned": [0, 0], "near": [1, 0], "reference": [2, 0]},
            "pinned_origin": "pinned",
            "near_origin": "near",
            "reference_origin": "reference",
            "force": {"distance_angstrom": 3.77, "line_length_angstrom": 5.52},
        },
        "overlap": {"mode": "identity"},
        "pairing": {"vortex_delta_ev": 0.0045, "no_vortex_delta_ev": 0.0040, "vortex_patch_factor": 0.6, "no_vortex_patch_factor": 0.85},
    }
    config_path = root / "workflow.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


def test_directory_workflow_runs_from_vasp_and_wannier90_dirs(tmp_path: Path) -> None:
    config_path = _prepare_case(tmp_path)
    output_dir = tmp_path / "results"

    summary = run_workflow(config_path, output_dir)

    assert summary["patch_summary"]["missing_clean_atom_count"] == 1
    assert summary["overlap_mode"] == "identity"
    assert summary["strict_paw_overlap"] is False
    assert summary["production_use_allowed"] is False
    assert len(summary["production_gate_failures"]) == 3
    assert np.isfinite(summary["pinning_energy_mev"])
    assert np.isfinite(summary["local_point_force_pn"])
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "origin_free_energies.csv").exists()


def test_cli_run_writes_summary(tmp_path: Path) -> None:
    config_path = _prepare_case(tmp_path)
    output_dir = tmp_path / "cli_results"

    exit_code = cli_main(["run", str(config_path), "--output", str(output_dir)])

    assert exit_code == 0
    payload = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert payload["patch_summary"]["missing_clean_atom_count"] == 1
    assert payload["production_use_allowed"] is False
    assert "pinning_energy_mev" in payload
