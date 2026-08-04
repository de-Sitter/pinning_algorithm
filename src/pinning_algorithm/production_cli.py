from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .gauge import boundary_overlap_initial_unitary, optimize_boundary_gauge
from .production_runner import run_production_workflow, validate_production_config


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_hoppings(path: Path) -> dict[tuple[int, int, int], np.ndarray]:
    archive = np.load(path, allow_pickle=False)
    hoppings: dict[tuple[int, int, int], np.ndarray] = {}
    for key in archive.files:
        if not key.startswith("R_"):
            continue
        parts = key[2:].split("_")
        if len(parts) != 3:
            raise ValueError(f"Invalid hopping key {key!r}; expected R_dx_dy_dz.")
        translation = tuple(int(part) for part in parts)
        hoppings[translation] = np.asarray(archive[key], dtype=np.complex128)
    if not hoppings:
        raise ValueError(f"No R_dx_dy_dz arrays found in {path}.")
    return hoppings


def _run_gauge(config_path: Path, output_dir: Path) -> dict[str, object]:
    config_path = config_path.resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Gauge config must be a YAML mapping.")
    for key in (
        "defect_hoppings",
        "clean_host_hoppings",
        "boundary_indices",
        "localized_basis_id",
        "clean_host_basis_id",
        "final_basis_id",
    ):
        if key not in raw:
            raise ValueError(f"Gauge config is missing {key!r}.")
    for key in ("localized_basis_id", "clean_host_basis_id", "final_basis_id"):
        if not str(raw[key]).strip():
            raise ValueError(f"Gauge config {key!r} must be non-empty.")
    base = config_path.parent
    defect_path = _resolve(base, str(raw["defect_hoppings"]))
    clean_path = _resolve(base, str(raw["clean_host_hoppings"]))
    boundary_path = _resolve(base, str(raw["boundary_indices"]))
    initial_path = (
        None if raw.get("initial_unitary") is None else _resolve(base, str(raw["initial_unitary"]))
    )
    host_overlap_path = (
        None
        if raw.get("host_cross_overlap") is None
        else _resolve(base, str(raw["host_cross_overlap"]))
    )
    if initial_path is not None and host_overlap_path is not None:
        raise ValueError("Set only one of initial_unitary and host_cross_overlap.")
    boundary_indices = np.asarray(np.load(boundary_path, allow_pickle=False), dtype=int)
    if host_overlap_path is not None:
        initial_unitary = boundary_overlap_initial_unitary(
            np.asarray(np.load(host_overlap_path, allow_pickle=False), dtype=np.complex128),
            boundary_indices=boundary_indices,
            singular_value_tolerance=float(
                raw.get("initialization_singular_value_tolerance", 1.0e-12)
            ),
        )
        initialization_mode = "boundary_core_polar_from_host_cross_overlap"
    elif initial_path is not None:
        initial_unitary = np.asarray(
            np.load(initial_path, allow_pickle=False), dtype=np.complex128
        )
        initialization_mode = "supplied_unitary"
    else:
        initial_unitary = None
        initialization_mode = "identity"
    result = optimize_boundary_gauge(
        defect_hoppings=_load_hoppings(defect_path),
        clean_host_hoppings=_load_hoppings(clean_path),
        boundary_indices=boundary_indices,
        initial_unitary=initial_unitary,
        max_iterations=int(raw.get("max_iterations", 200)),
        gradient_tolerance=float(raw.get("gradient_tolerance", 1.0e-10)),
        relative_tolerance=float(raw.get("relative_tolerance", 1.0e-12)),
    )
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    q_path = output_dir / "global_gauge_q.npy"
    np.save(q_path, result.unitary)
    payload: dict[str, object] = {
        "kind": "boundary_hamiltonian_mismatch_only_global_gauge_v2",
        "status": "passed" if result.converged else "not_converged",
        "production_use_allowed": bool(result.converged),
        "objective": "sum_R ||[Q^dagger H_defect(R) Q - H_clean_host(R)]_boundary_rows||_F^2",
        "regularizer": None,
        "localized_basis_id": str(raw["localized_basis_id"]),
        "clean_host_basis_id": str(raw["clean_host_basis_id"]),
        "final_basis_id": str(raw["final_basis_id"]),
        "initialization": {
            "mode": initialization_mode,
            "overlap_enters_objective": False,
            "host_cross_overlap": None
            if host_overlap_path is None
            else {"path": str(host_overlap_path), "sha256": _sha256(host_overlap_path)},
            "supplied_unitary": None
            if initial_path is None
            else {"path": str(initial_path), "sha256": _sha256(initial_path)},
        },
        "inputs": {
            "defect_hoppings": {"path": str(defect_path), "sha256": _sha256(defect_path)},
            "clean_host_hoppings": {"path": str(clean_path), "sha256": _sha256(clean_path)},
            "boundary_indices": {"path": str(boundary_path), "sha256": _sha256(boundary_path)},
        },
        "unitary_file": str(q_path),
        "unitary_sha256": _sha256(q_path),
        "objective_before_ev2": result.objective_before_ev2,
        "objective_after_ev2": result.objective_after_ev2,
        "mismatch_before_ev": result.mismatch_before_ev,
        "mismatch_after_ev": result.mismatch_after_ev,
        "iterations": result.iterations,
        "converged": result.converged,
        "stopped_reason": result.stopped_reason,
        "history": list(result.history),
    }
    (output_dir / "gauge_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pinning-production")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="validate a strict production manifest")
    validate.add_argument("config", type=Path)
    validate.add_argument("--allow-nonproduction", action="store_true")

    run = subparsers.add_parser("run", help="run the projected post-VASP/Wannier workflow")
    run.add_argument("config", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--allow-nonproduction", action="store_true")
    run.add_argument("--no-save-eigenvalues", action="store_true")

    gauge = subparsers.add_parser(
        "optimize-gauge",
        help="optimize one parameter-free global defect gauge against boundary H mismatch",
    )
    gauge.add_argument("config", type=Path)
    gauge.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    exit_code = 0
    if args.command == "validate":
        payload = validate_production_config(
            args.config,
            allow_nonproduction=bool(args.allow_nonproduction),
        )
    elif args.command == "run":
        payload = run_production_workflow(
            args.config,
            args.output,
            allow_nonproduction=bool(args.allow_nonproduction),
            save_eigenvalues=not bool(args.no_save_eigenvalues),
        )
    elif args.command == "optimize-gauge":
        payload = _run_gauge(args.config, args.output)
        if not bool(payload["production_use_allowed"]):
            exit_code = 2
    else:
        raise ValueError(f"Unhandled command {args.command!r}.")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
