from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import yaml

from pinning_algorithm.workflow_runner import run_workflow


ROOT = Path(__file__).resolve().parent
RUN_ROOT = ROOT / "_toy_run"
CELL = np.array([[3.77, 0.0, 0.0], [0.0, 3.77, 0.0], [0.0, 0.0, 5.52]], dtype=float)
FE_ORBITALS = 5
SE_ORBITALS = 3


def _write_poscar(path: Path, species: list[str], counts: list[int], positions: list[list[float]]) -> None:
    lines = [
        "FeSe Fe-vacancy toy",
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


def _write_hr(path: Path, blocks: dict[tuple[int, int, int], np.ndarray]) -> None:
    first = next(iter(blocks.values()))
    norb = int(first.shape[0])
    keys = list(blocks)
    lines = ["created by FeSe Fe-vacancy toy", str(norb), str(len(keys)), " ".join("1" for _ in keys)]
    for key in keys:
        matrix = blocks[key]
        for row in range(norb):
            for col in range(norb):
                value = complex(matrix[row, col])
                lines.append(
                    f"{key[0]} {key[1]} {key[2]} {row + 1} {col + 1} {value.real:.12f} {value.imag:.12f}"
                )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_centres(path: Path, frac_positions: list[list[float]], counts: list[int]) -> None:
    rows = []
    for frac, count in zip(frac_positions, counts):
        cart = np.asarray(frac, dtype=float) @ CELL
        for _ in range(count):
            rows.append(f"X {cart[0]:.10f} {cart[1]:.10f} {cart[2]:.10f}")
    path.write_text(f"{len(rows)}\ncentres\n" + "\n".join(rows) + "\n", encoding="utf-8")


def _clean_hamiltonian() -> np.ndarray:
    matrix = np.diag(
        [
            -0.08,
            -0.04,
            -0.02,
            0.03,
            0.07,
            -0.08,
            -0.04,
            -0.02,
            0.03,
            0.07,
            -0.55,
            -0.48,
            -0.42,
            -0.55,
            -0.48,
            -0.42,
        ]
    ).astype(np.complex128)
    matrix[0:5, 5:10] = 0.015 * np.eye(FE_ORBITALS)
    matrix[5:10, 0:5] = matrix[0:5, 5:10].conjugate().T
    matrix[0:5, 10:13] = 0.010
    matrix[10:13, 0:5] = matrix[0:5, 10:13].conjugate().T
    matrix[5:10, 13:16] = 0.010
    matrix[13:16, 5:10] = matrix[5:10, 13:16].conjugate().T
    return matrix


def _defect_hamiltonian() -> np.ndarray:
    matrix = np.diag(
        [
            -0.065,
            -0.030,
            -0.010,
            0.045,
            0.085,
            -0.530,
            -0.465,
            -0.405,
            -0.535,
            -0.470,
            -0.410,
        ]
    ).astype(np.complex128)
    matrix[0:5, 5:8] = 0.018
    matrix[5:8, 0:5] = matrix[0:5, 5:8].conjugate().T
    matrix[0:5, 8:11] = 0.012
    matrix[8:11, 0:5] = matrix[0:5, 8:11].conjugate().T
    return matrix


def _clean_intercell_hopping() -> np.ndarray:
    matrix = np.zeros((16, 16), dtype=np.complex128)
    matrix[0:5, 0:5] = 0.006 * np.eye(FE_ORBITALS)
    matrix[5:10, 5:10] = 0.006 * np.eye(FE_ORBITALS)
    matrix[10:13, 10:13] = 0.003 * np.eye(SE_ORBITALS)
    matrix[13:16, 13:16] = 0.003 * np.eye(SE_ORBITALS)
    return matrix


def _prepare_toy_directories() -> Path:
    if RUN_ROOT.exists():
        shutil.rmtree(RUN_ROOT)
    clean_vasp = RUN_ROOT / "clean_vasp"
    defect_vasp = RUN_ROOT / "defect_vasp"
    clean_w90 = RUN_ROOT / "clean_wannier90"
    defect_w90 = RUN_ROOT / "defect_wannier90"
    for directory in (clean_vasp, defect_vasp, clean_w90, defect_w90):
        directory.mkdir(parents=True)

    clean_positions = [
        [0.0, 0.0, 0.5],
        [0.5, 0.5, 0.5],
        [0.0, 0.5, 0.735],
        [0.5, 0.0, 0.265],
    ]
    defect_positions = [
        [0.5, 0.5, 0.5],
        [0.0, 0.5, 0.735],
        [0.5, 0.0, 0.265],
    ]
    _write_poscar(clean_vasp / "POSCAR", ["Fe", "Se"], [2, 2], clean_positions)
    _write_poscar(defect_vasp / "POSCAR", ["Fe", "Se"], [1, 2], defect_positions)
    clean_hop = _clean_intercell_hopping()
    _write_hr(
        clean_w90 / "wannier90_hr.dat",
        {
            (0, 0, 0): _clean_hamiltonian(),
            (1, 0, 0): clean_hop,
            (-1, 0, 0): clean_hop.conjugate().T,
        },
    )
    _write_hr(defect_w90 / "wannier90_hr.dat", {(0, 0, 0): _defect_hamiltonian()})
    _write_centres(clean_w90 / "wannier90_centres.xyz", clean_positions, [FE_ORBITALS, FE_ORBITALS, SE_ORBITALS, SE_ORBITALS])
    _write_centres(defect_w90 / "wannier90_centres.xyz", defect_positions, [FE_ORBITALS, SE_ORBITALS, SE_ORBITALS])

    config = {
        "system": "FeSe Fe vacancy toy directory workflow",
        "inputs": {
            "clean": {"vasp_dir": "clean_vasp", "wannier_dir": "clean_wannier90", "seedname": "wannier90"},
            "defect": {"vasp_dir": "defect_vasp", "wannier_dir": "defect_wannier90", "seedname": "wannier90"},
        },
        "orbital_map": {"Fe": ["dxy", "dxz", "dyz", "dz2", "dx2-y2"], "Se": ["px", "py", "pz"]},
        "defect": {"kind": "vacancy", "species": "Fe", "position_tolerance": 1.0e-5},
        "workflow": {
            "lattice_shape": [3, 1],
            "origins": {"pinned": [1, 0], "near": [0, 0], "reference": [2, 0]},
            "pinned_origin": "pinned",
            "near_origin": "near",
            "reference_origin": "reference",
            "force": {"distance_angstrom": 3.77, "line_length_angstrom": 5.52},
        },
        "overlap": {"mode": "identity"},
        "pairing": {
            "vortex_delta_ev": 0.0045,
            "no_vortex_delta_ev": 0.0040,
            "vortex_patch_factor": 0.60,
            "no_vortex_patch_factor": 0.85,
        },
    }
    config_path = RUN_ROOT / "workflow.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


def main() -> None:
    config_path = _prepare_toy_directories()
    summary = run_workflow(config_path, RUN_ROOT / "results")
    print("FeSe Fe-vacancy directory workflow")
    print("production use allowed: false (directory smoke test)")
    print(f"input root: {RUN_ROOT}")
    print(f"missing Fe atoms: {summary['patch_summary']['missing_clean_atom_count']}")
    print(f"overlap mode: {summary['overlap_mode']}")
    print(f"toy U_pin: {summary['pinning_energy_mev']:.6f} meV")
    print(f"toy local point force: {summary['local_point_force_pn']:.6f} pN")
    print(json.dumps({"summary_json": str(RUN_ROOT / "results" / "summary.json")}, indent=2))


if __name__ == "__main__":
    main()
