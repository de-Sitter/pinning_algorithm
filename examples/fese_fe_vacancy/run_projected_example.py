from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pinning_algorithm.production_runner import PAIRING_SCOPE, run_production_workflow  # noqa: E402


def _save(path: Path, array: np.ndarray, basis_id: str) -> dict[str, str]:
    np.save(path, array)
    return {"path": str(path), "basis_id": basis_id}


def build_example(output_root: Path) -> Path:
    """Create a small FeSe Fe-vacancy-shaped numerical contract fixture."""

    input_root = output_root / "inputs"
    input_root.mkdir(parents=True, exist_ok=True)
    clean_spectrum = np.tile(np.linspace(-1.2, 1.2, 41), 3)
    clean_spectrum_file = input_root / "clean_coupling_spectrum.npy"
    np.save(clean_spectrum_file, clean_spectrum)

    origins: dict[str, dict[str, dict[str, str]]] = {}
    labels = ("origin_0_0", "origin_1_1", "origin_2_2", "origin_3_3")
    for index, label in enumerate(labels):
        basis_id = f"synthetic-final-basis-{label}"
        diagonal = np.array([-0.82, -0.48, -0.19, -0.04, 0.10, 0.29, 0.57, 0.94])
        diagonal += 0.003 * index * np.array([1, -1, 1, -1, 1, -1, 1, -1])
        h0 = np.diag(diagonal).astype(np.complex128)
        h0[2, 3] = h0[3, 2] = 0.021
        h0[4, 5] = h0[5, 4] = -0.016

        overlap = np.eye(8, dtype=np.complex128)
        overlap[0, 6] = overlap[6, 0] = 0.018
        overlap[1, 7] = overlap[7, 1] = -0.012

        no_vortex = np.diag(np.full(8, 0.0052, dtype=np.complex128))
        vortex = np.diag(np.linspace(0.0030, 0.0054, 8).astype(np.complex128))
        vortex[3, 4] = vortex[4, 3] = 1.5e-4 * (index + 1)
        no_vortex[3, 4] = no_vortex[4, 3] = 0.5e-4

        origins[label] = {
            "hamiltonian": _save(input_root / f"{label}_h0.npy", h0, basis_id),
            "overlap": _save(input_root / f"{label}_s.npy", overlap, basis_id),
            "vortex_pairing": _save(input_root / f"{label}_delta_v.npy", vortex, basis_id),
            "no_vortex_pairing": _save(
                input_root / f"{label}_delta_n.npy", no_vortex, basis_id
            ),
        }

    manifest = {
        "schema_version": "2.0",
        "system": "FeSe Fe vacancy synthetic projected-workflow example",
        "method": {
            "target_count": 6,
            "target_occupied_per_spin": 4.15,
            "smearing_ev": 1.0e-4,
            "delta0_ev": 0.0055,
            "coupling_spectrum": {"path": str(clean_spectrum_file)},
            "coupling_normalization": int(clean_spectrum.size),
        },
        "provenance": {
            "localized_wannier_basis_orthonormal": True,
            "lowdin_applied": False,
            "paw_generalized_overlap": False,
            "paw_all_electron_pairing": False,
            "full_bvk_pairing_domain": False,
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
            "near_distance_angstrom": 33.135,
            "line_length_angstrom": 5.5,
        },
    }
    manifest_path = output_root / "production_example.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the small FeSe Fe-vacancy projected-workflow contract example."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="External output directory; no files are written into the source tree.",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = build_example(output)
    summary = run_production_workflow(
        manifest,
        output / "results",
        allow_nonproduction=True,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
