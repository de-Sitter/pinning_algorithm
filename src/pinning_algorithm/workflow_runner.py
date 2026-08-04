from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .bdg import bdg_free_energy, pinning_energy_cycle
from .config import load_workflow_config, require_keys
from .defects import AtomKey, build_defect_patch
from .io_vasp import find_structure_file, read_poscar
from .io_wannier90 import load_wannier90_model
from .stitching import build_finite_hamiltonian, build_finite_overlap


MEV_PER_ANGSTROM_TO_PN = 1.602176634


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (base / path).resolve()


def _load_case(config_dir: Path, case_config: Mapping[str, Any], orbital_map: Mapping[str, list[str]]):
    if "structure_file" in case_config:
        structure_file = _resolve(config_dir, str(case_config["structure_file"]))
    else:
        structure_file = find_structure_file(_resolve(config_dir, str(case_config["vasp_dir"])))
    structure = read_poscar(structure_file)
    model = load_wannier90_model(
        structure,
        _resolve(config_dir, str(case_config["wannier_dir"])),
        seedname=str(case_config.get("seedname", "wannier90")),
        orbital_map=orbital_map,
        centres_file=None if "centres_file" not in case_config else _resolve(config_dir, str(case_config["centres_file"])),
    )
    return structure, model


def _parse_atom_key(raw: Any) -> AtomKey:
    if isinstance(raw, int):
        return int(raw)
    if isinstance(raw, list) and len(raw) == 2:
        return (str(raw[0]), int(raw[1]))
    if isinstance(raw, tuple) and len(raw) == 2:
        return (str(raw[0]), int(raw[1]))
    raise ValueError(f"Invalid patch atom key {raw!r}.")


def _load_cross_overlap_blocks(config_dir: Path, overlap_config: Mapping[str, Any]) -> dict:
    mode = str(overlap_config.get("mode", "identity"))
    if mode == "identity":
        return {}
    if mode != "npz-blocks":
        raise ValueError("overlap.mode must be 'identity' or 'npz-blocks'.")
    path = _resolve(config_dir, str(overlap_config["path"]))
    payload = np.load(path, allow_pickle=False)
    metadata = json.loads(str(payload["metadata_json"].item()))
    blocks = {}
    for item in metadata:
        patch_key = _parse_atom_key(item["patch_atom_key"])
        relative = tuple(int(x) for x in item["clean_relative_key"])
        if len(relative) != 3:
            raise ValueError(f"Invalid clean_relative_key in {path}: {relative!r}.")
        blocks[(patch_key, relative)] = np.asarray(payload[item["array"]], dtype=np.complex128)
    return blocks


def _onsite_pairing(labels: list[dict[str, Any]], *, base_ev: float, patch_factor: float) -> np.ndarray:
    diagonal = np.full(len(labels), float(base_ev), dtype=np.complex128)
    for label in labels:
        if label.get("source") in {"matched", "substitution", "extra"}:
            diagonal[int(label["basis_index"])] *= float(patch_factor)
    return np.diag(diagonal)


def _origin_distance_angstrom(origin_a: tuple[int, int], origin_b: tuple[int, int], cell: np.ndarray) -> float:
    delta = np.array([origin_a[0] - origin_b[0], origin_a[1] - origin_b[1], 0.0], dtype=float)
    return float(np.linalg.norm(delta @ np.asarray(cell, dtype=float)))


def _write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_workflow(config_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Run the directory-based point-defect pinning workflow."""

    config_path = Path(config_path)
    config_dir = config_path.parent.resolve()
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    config = load_workflow_config(config_path)
    require_keys(config, ["inputs", "orbital_map", "defect", "workflow", "pairing"], context="workflow config")
    inputs = config["inputs"]
    require_keys(inputs, ["clean", "defect"], context="inputs")

    orbital_map = {str(key): [str(item) for item in value] for key, value in config["orbital_map"].items()}
    clean_structure, clean_model = _load_case(config_dir, inputs["clean"], orbital_map)
    defect_structure, defect_model = _load_case(config_dir, inputs["defect"], orbital_map)
    patch = build_defect_patch(
        clean_structure,
        defect_structure,
        clean_model,
        defect_model,
        defect_to_clean_species=config["defect"].get("defect_to_clean_species"),
        position_tol=float(config["defect"].get("position_tolerance", 1.0e-4)),
    )

    workflow = config["workflow"]
    origins = {str(key): (int(value[0]), int(value[1])) for key, value in workflow["origins"].items()}
    pinned_label = str(workflow.get("pinned_origin", "pinned"))
    reference_label = str(workflow.get("reference_origin", "reference"))
    near_label = str(workflow.get("near_origin", "near"))
    for label in (pinned_label, reference_label, near_label):
        if label not in origins:
            raise ValueError(f"workflow origin {label!r} is not present in workflow.origins.")

    overlap_config = config.get("overlap", {"mode": "identity"})
    overlap_mode = str(overlap_config.get("mode", "identity"))
    cross_overlap_blocks = _load_cross_overlap_blocks(config_dir, overlap_config)
    pairing = config["pairing"]

    rows: list[dict[str, Any]] = []
    deltas: dict[str, float] = {}
    for label, origin in origins.items():
        finite_h0 = build_finite_hamiltonian(
            patch,
            lattice_shape=workflow["lattice_shape"],
            patch_origin_cells=origin,
            chemical_potential_ev=float(workflow.get("chemical_potential_ev", 0.0)),
        )
        finite_s = build_finite_overlap(
            patch,
            lattice_shape=workflow["lattice_shape"],
            patch_origin_cells=origin,
            cross_overlap_blocks=cross_overlap_blocks,
        )
        h0 = finite_h0.h0.toarray()
        overlap = finite_s.s.toarray()
        vortex = bdg_free_energy(
            h0,
            _onsite_pairing(
                finite_h0.orbital_labels,
                base_ev=float(pairing["vortex_delta_ev"]),
                patch_factor=float(pairing.get("vortex_patch_factor", 1.0)),
            ),
            overlap=overlap,
            condensation_energy_ev=float(pairing.get("vortex_condensation_energy_ev", 0.0)),
        )
        no_vortex = bdg_free_energy(
            h0,
            _onsite_pairing(
                finite_h0.orbital_labels,
                base_ev=float(pairing["no_vortex_delta_ev"]),
                patch_factor=float(pairing.get("no_vortex_patch_factor", 1.0)),
            ),
            overlap=overlap,
            condensation_energy_ev=float(pairing.get("no_vortex_condensation_energy_ev", 0.0)),
        )
        delta = vortex.total_free_energy_ev - no_vortex.total_free_energy_ev
        deltas[label] = float(delta)
        rows.append(
            {
                "origin": label,
                "origin_x": origin[0],
                "origin_y": origin[1],
                "n_particle_dim": finite_h0.summary["n_particle_dim"],
                "vortex_free_energy_ev": vortex.total_free_energy_ev,
                "no_vortex_free_energy_ev": no_vortex.total_free_energy_ev,
                "delta_v_minus_n_ev": delta,
                "delta_v_minus_n_mev": 1000.0 * delta,
            }
        )

    cycle = pinning_energy_cycle(
        pinned_vortex_ev=deltas[pinned_label],
        pinned_no_vortex_ev=0.0,
        reference_vortex_ev=deltas[reference_label],
        reference_no_vortex_ev=0.0,
    )
    force_cfg = workflow.get("force", {})
    force_distance = float(
        force_cfg.get(
            "distance_angstrom",
            _origin_distance_angstrom(origins[pinned_label], origins[near_label], clean_structure.cell),
        )
    )
    if force_distance <= 0.0:
        raise ValueError("Force distance must be positive.")
    local_energy_mev = abs(1000.0 * (deltas[pinned_label] - deltas[near_label]))
    point_force_pn = local_energy_mev * MEV_PER_ANGSTROM_TO_PN / force_distance
    c_axis_angstrom = float(force_cfg.get("line_length_angstrom", np.linalg.norm(clean_structure.cell[2])))
    line_force_n_per_m = point_force_pn * 1.0e-2 / c_axis_angstrom

    summary = {
        "kind": "pinning_algorithm_directory_smoke_workflow_v1",
        "production_use_allowed": False,
        "production_gate_failures": [
            "Pairing is a configured onsite model rather than a full-BvK PAW all-electron matrix.",
            "The normal problem is not projected with a common physical cutoff and occupancy-derived chemical potential.",
            "The counterterm is not evaluated from the projected pairing Frobenius norm and g(Ec).",
        ],
        "system": config.get("system", "point-defect-workflow"),
        "overlap_mode": overlap_mode,
        "strict_paw_overlap": overlap_mode != "identity",
        "identity_overlap_warning": None
        if overlap_mode != "identity"
        else "Identity overlap is a debug/approximation mode and is not a strict PAW generalized-S result.",
        "patch_summary": patch.summary,
        "pinned_origin": pinned_label,
        "reference_origin": reference_label,
        "near_origin": near_label,
        "pinning_energy_ev": cycle.pinning_energy_ev,
        "pinning_energy_mev": cycle.pinning_energy_mev,
        "local_energy_33_22_mev": local_energy_mev,
        "local_force_distance_angstrom": force_distance,
        "local_point_force_pn": point_force_pn,
        "local_force_n_per_m": line_force_n_per_m,
        "origin_rows_csv": str(output_root / "origin_free_energies.csv"),
    }
    _write_rows_csv(output_root / "origin_free_energies.csv", rows)
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
