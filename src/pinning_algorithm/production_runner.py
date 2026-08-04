from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml
from scipy import sparse

from .production import (
    CUTOFF_INCLUSION_TOLERANCE_EV,
    ChemicalPotentialResult,
    NormalEigensystem,
    OriginFreeEnergy,
    common_projected_cutoff_ev,
    evaluate_origin,
    inv_g_from_clean_spectrum,
    pinning_components_ev,
    solve_chemical_potential,
    solve_generalized_normal_eigensystem,
    validate_same_selected_cutoff,
)


MEV_PER_ANGSTROM_TO_PN = 1.602176634
PRODUCTION_SCHEMA_VERSION = "2.0"
PAIRING_SCOPE = (
    "paw_dense_defect_patch__diagonal_clean_exterior__zero_realspace_cross_pairing"
)


def _require(mapping: Mapping[str, Any], keys: list[str], *, context: str) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ValueError(f"Missing {context} keys: {missing}.")


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _descriptor(raw: Any, *, default_key: str | None = None) -> dict[str, Any]:
    if isinstance(raw, (str, Path)):
        return {"path": str(raw), "key": default_key}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Invalid array descriptor {raw!r}.")
    value = dict(raw)
    if "path" not in value:
        raise ValueError(f"Array descriptor has no path: {raw!r}.")
    if default_key is not None and "key" not in value:
        value["key"] = default_key
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_record(path: Path, *, with_sha256: bool) -> dict[str, Any]:
    stat = path.stat()
    record: dict[str, Any] = {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if with_sha256:
        record["sha256"] = _sha256(path)
    return record


def _load_array(
    base: Path,
    raw_descriptor: Any,
    *,
    name: str,
    records: list[dict[str, Any]],
    record_sha256: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    descriptor = _descriptor(raw_descriptor)
    path = _resolve(base, str(descriptor["path"]))
    if not path.is_file():
        raise FileNotFoundError(f"{name}: file does not exist: {path}")
    expected_digest = descriptor.get("sha256")
    needs_digest = bool(record_sha256 or expected_digest)
    record = {"role": name, **_file_record(path, with_sha256=needs_digest)}
    if expected_digest is not None and record.get("sha256") != str(expected_digest).lower():
        raise ValueError(f"{name}: SHA-256 mismatch for {path}.")
    records.append(record)

    if path.suffix == ".npy":
        value = np.load(path, allow_pickle=False)
    elif path.suffix == ".npz":
        try:
            value = sparse.load_npz(path).toarray()
        except (ValueError, KeyError, TypeError):
            archive = np.load(path, allow_pickle=False)
            key = descriptor.get("key")
            if key is None:
                keys = list(archive.files)
                if len(keys) != 1:
                    raise ValueError(
                        f"{name}: NPZ contains {keys}; set an explicit descriptor key."
                    )
                key = keys[0]
            if str(key) not in archive.files:
                raise ValueError(f"{name}: NPZ key {key!r} is absent from {path}.")
            value = archive[str(key)]
    else:
        raise ValueError(f"{name}: supported formats are .npy and .npz, got {path.suffix!r}.")
    array = np.asarray(value)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name}: array contains non-finite values.")
    return array, descriptor


def _provenance_failures(provenance: Mapping[str, Any]) -> list[str]:
    expected = {
        "localized_wannier_basis_orthonormal": True,
        "lowdin_applied": False,
        "paw_generalized_overlap": True,
        "paw_all_electron_pairing": True,
        "full_bvk_pairing_domain": True,
        "same_fixed_global_q_all_cases": True,
        "global_q_objective": "boundary_hamiltonian_mismatch_only",
        "delta_transform": "Q_dagger_Delta_Q_star",
        "pairing_scope": PAIRING_SCOPE,
    }
    failures = []
    for key, required in expected.items():
        actual = provenance.get(key)
        if actual != required:
            failures.append(f"provenance.{key}={actual!r}; required {required!r}")
    return failures


def load_production_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path).resolve()
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Production config must contain a YAML mapping.")
    config = dict(payload)
    _require(
        config,
        ["schema_version", "system", "method", "provenance", "origins", "observables"],
        context="production config",
    )
    if str(config["schema_version"]) != PRODUCTION_SCHEMA_VERSION:
        raise ValueError(
            f"schema_version must be {PRODUCTION_SCHEMA_VERSION!r}, "
            f"got {config['schema_version']!r}."
        )
    if not isinstance(config["origins"], Mapping) or len(config["origins"]) < 2:
        raise ValueError("origins must define at least two matrix sets.")
    return config


def validate_production_config(
    config_path: str | Path,
    *,
    allow_nonproduction: bool = False,
) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    config = load_production_config(config_path)
    provenance = dict(config["provenance"])
    failures = _provenance_failures(provenance)
    method = dict(config["method"])
    _require(
        method,
        [
            "target_count",
            "target_occupied_per_spin",
            "smearing_ev",
            "delta0_ev",
            "coupling_spectrum",
        ],
        context="method",
    )
    if int(method["target_count"]) <= 0:
        failures.append("method.target_count must be positive")
    if float(method["smearing_ev"]) <= 0.0:
        failures.append("method.smearing_ev must be positive")
    if float(method["delta0_ev"]) <= 0.0:
        failures.append("method.delta0_ev must be positive")

    observables = dict(config["observables"])
    _require(
        observables,
        ["pinned_origin", "reference_origin", "near_origin", "near_distance_angstrom", "line_length_angstrom"],
        context="observables",
    )
    origin_labels = set(str(key) for key in config["origins"])
    for key in ("pinned_origin", "reference_origin", "near_origin"):
        if str(observables[key]) not in origin_labels:
            failures.append(f"observables.{key} is not an origin label")
    if float(observables["near_distance_angstrom"]) <= 0.0:
        failures.append("observables.near_distance_angstrom must be positive")
    if float(observables["line_length_angstrom"]) <= 0.0:
        failures.append("observables.line_length_angstrom must be positive")

    for label, raw_origin in config["origins"].items():
        if not isinstance(raw_origin, Mapping):
            failures.append(f"origins.{label} must be a mapping")
            continue
        origin = dict(raw_origin)
        required = ["hamiltonian", "overlap", "vortex_pairing", "no_vortex_pairing"]
        missing = [key for key in required if key not in origin]
        failures.extend(f"origins.{label}.{key} is missing" for key in missing)
        basis_ids = []
        for key in required:
            if key not in origin:
                continue
            descriptor = _descriptor(origin[key])
            path = _resolve(config_path.parent, str(descriptor["path"]))
            if not path.is_file():
                failures.append(f"origins.{label}.{key} file is missing: {path}")
            basis_ids.append(descriptor.get("basis_id"))
        if any(value is None or str(value).strip() == "" for value in basis_ids):
            failures.append(f"origins.{label} matrix descriptors require basis_id")
        elif len(set(str(value) for value in basis_ids)) != 1:
            failures.append(f"origins.{label} H0/S/Delta basis_id values differ")

    coupling_descriptor = _descriptor(method["coupling_spectrum"])
    coupling_path = _resolve(config_path.parent, str(coupling_descriptor["path"]))
    if not coupling_path.is_file():
        failures.append(f"method.coupling_spectrum file is missing: {coupling_path}")

    if failures and not allow_nonproduction:
        formatted = "\n".join(f"- {item}" for item in failures)
        raise ValueError(f"Production manifest validation failed:\n{formatted}")
    return {
        "schema_version": PRODUCTION_SCHEMA_VERSION,
        "config": str(config_path),
        "status": "passed" if not failures else "nonproduction_allowed",
        "production_use_allowed": not failures,
        "failures": failures,
    }


def _chemical_potential_dict(result: ChemicalPotentialResult) -> dict[str, float]:
    return {
        "mu_ev": result.mu_ev,
        "target_occupied_per_spin": result.target_occupied_per_spin,
        "occupation_check": result.occupation_check,
        "residual": result.residual,
        "smearing_ev": result.smearing_ev,
    }


def _free_energy_dict(result: Any, spectra_file: str | None) -> dict[str, Any]:
    return {
        "trace_abs_ev": result.trace_abs_ev,
        "quasiparticle_energy_ev": result.quasiparticle_energy_ev,
        "counterterm_energy_ev": result.counterterm_energy_ev,
        "total_free_energy_ev": result.total_free_energy_ev,
        "projected_pairing_frobenius_sq_ev2": result.projected_pairing_frobenius_sq_ev2,
        "particle_hole_max_abs_ev": result.particle_hole_max_abs_ev,
        "pairing_symmetry_max_abs_ev": result.pairing_symmetry_max_abs_ev,
        "selected_count": result.selected_count,
        "cutoff_ev": result.cutoff_ev,
        "inv_g_ev_inv": result.inv_g_ev_inv,
        "eigenvalues_file": spectra_file,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_production_workflow(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    allow_nonproduction: bool = False,
    save_eigenvalues: bool = True,
) -> dict[str, Any]:
    """Run the strict post-VASP/Wannier projected free-energy workflow."""

    config_path = Path(config_path).resolve()
    validation = validate_production_config(
        config_path,
        allow_nonproduction=allow_nonproduction,
    )
    config = load_production_config(config_path)
    base = config_path.parent
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    spectra_dir = output / "spectra"
    if save_eigenvalues:
        spectra_dir.mkdir(parents=True, exist_ok=True)

    method = dict(config["method"])
    target_count = int(method["target_count"])
    target_occupation = float(method["target_occupied_per_spin"])
    smearing = float(method["smearing_ev"])
    delta0 = float(method["delta0_ev"])
    record_sha256 = bool(method.get("record_input_sha256", False))
    records: list[dict[str, Any]] = []

    clean_spectrum, _ = _load_array(
        base,
        method["coupling_spectrum"],
        name="coupling_spectrum",
        records=records,
        record_sha256=record_sha256,
    )
    clean_spectrum = np.asarray(clean_spectrum, dtype=float).ravel()
    coupling_normalization = float(method.get("coupling_normalization", clean_spectrum.size))

    eigensystems: dict[str, NormalEigensystem] = {}
    chemical_potentials: dict[str, ChemicalPotentialResult] = {}
    pairings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for raw_label, raw_origin in config["origins"].items():
        label = str(raw_label)
        origin = dict(raw_origin)
        h0, _ = _load_array(
            base,
            origin["hamiltonian"],
            name=f"{label}.hamiltonian",
            records=records,
            record_sha256=record_sha256,
        )
        overlap, _ = _load_array(
            base,
            origin["overlap"],
            name=f"{label}.overlap",
            records=records,
            record_sha256=record_sha256,
        )
        vortex_delta, _ = _load_array(
            base,
            origin["vortex_pairing"],
            name=f"{label}.vortex_pairing",
            records=records,
            record_sha256=record_sha256,
        )
        no_vortex_delta, _ = _load_array(
            base,
            origin["no_vortex_pairing"],
            name=f"{label}.no_vortex_pairing",
            records=records,
            record_sha256=record_sha256,
        )
        dimensions = {tuple(value.shape) for value in (h0, overlap, vortex_delta, no_vortex_delta)}
        if len(dimensions) != 1:
            raise ValueError(f"{label}: H0/S/Delta dimensions differ: {sorted(dimensions)}.")
        eigensystem = solve_generalized_normal_eigensystem(h0, overlap)
        if target_count > eigensystem.eigenvalues_ev.size:
            raise ValueError(
                f"{label}: target_count={target_count} exceeds basis dimension "
                f"{eigensystem.eigenvalues_ev.size}."
            )
        chemical = solve_chemical_potential(
            eigensystem.eigenvalues_ev,
            target_occupied_per_spin=target_occupation,
            smearing_ev=smearing,
        )
        eigensystems[label] = eigensystem
        chemical_potentials[label] = chemical
        pairings[label] = (
            np.asarray(vortex_delta, dtype=np.complex128),
            np.asarray(no_vortex_delta, dtype=np.complex128),
        )

    common_cutoff = common_projected_cutoff_ev(
        {label: value.eigenvalues_ev for label, value in eigensystems.items()},
        {label: value.mu_ev for label, value in chemical_potentials.items()},
        target_count=target_count,
    )
    origins: dict[str, OriginFreeEnergy] = {}
    for label, eigensystem in eigensystems.items():
        chemical = chemical_potentials[label]
        inv_g = inv_g_from_clean_spectrum(
            clean_spectrum,
            mu_ev=chemical.mu_ev,
            delta0_ev=delta0,
            cutoff_ev=common_cutoff,
            normalization=coupling_normalization,
        )
        vortex_delta, no_vortex_delta = pairings[label]
        origins[label] = evaluate_origin(
            label=label,
            eigensystem=eigensystem,
            chemical_potential=chemical,
            cutoff_ev=common_cutoff,
            vortex_pairing_ev=vortex_delta,
            no_vortex_pairing_ev=no_vortex_delta,
            inv_g_ev_inv=inv_g,
            save_eigenvalues=save_eigenvalues,
        )
    validate_same_selected_cutoff(list(origins.values()))

    observables = dict(config["observables"])
    pinned_label = str(observables["pinned_origin"])
    reference_label = str(observables["reference_origin"])
    near_label = str(observables["near_origin"])
    components = pinning_components_ev(
        origins,
        pinned_label=pinned_label,
        reference_label=reference_label,
    )
    near_components = pinning_components_ev(
        origins,
        pinned_label=pinned_label,
        reference_label=near_label,
    )
    distance = float(observables["near_distance_angstrom"])
    line_length = float(observables["line_length_angstrom"])
    local_energy_mev = float(1000.0 * near_components["total_ev"])
    point_force_pn = float(abs(local_energy_mev) * MEV_PER_ANGSTROM_TO_PN / distance)
    line_force_n_per_m = float(point_force_pn * 1.0e-2 / line_length)

    rows: list[dict[str, Any]] = []
    origin_payload: dict[str, Any] = {}
    failures = list(validation["failures"])
    for label, result in origins.items():
        vortex_file: str | None = None
        no_vortex_file: str | None = None
        if save_eigenvalues:
            vortex_path = spectra_dir / f"{label}_vortex_eigenvalues_ev.npy"
            no_vortex_path = spectra_dir / f"{label}_no_vortex_eigenvalues_ev.npy"
            np.save(vortex_path, result.vortex.eigenvalues_ev)
            np.save(no_vortex_path, result.no_vortex.eigenvalues_ev)
            vortex_file = str(vortex_path)
            no_vortex_file = str(no_vortex_path)
        if result.vortex.particle_hole_max_abs_ev > 1.0e-8:
            failures.append(f"{label} vortex particle-hole error exceeds 1e-8 eV")
        if result.no_vortex.particle_hole_max_abs_ev > 1.0e-8:
            failures.append(f"{label} no-vortex particle-hole error exceeds 1e-8 eV")
        if eigensystems[label].residual_max_abs_ev > 1.0e-8:
            failures.append(f"{label} generalized-eigensystem residual exceeds 1e-8 eV")
        if abs(result.chemical_potential.residual) > 1.0e-8:
            failures.append(f"{label} occupation residual exceeds 1e-8")
        rows.append(
            {
                "origin": label,
                "mu_ev": result.chemical_potential.mu_ev,
                "selected_count": result.vortex.selected_count,
                "common_cutoff_ev": common_cutoff,
                "delta_qp_v_minus_n_mev": 1000.0 * result.delta_quasiparticle_ev,
                "delta_counterterm_v_minus_n_mev": 1000.0 * result.delta_counterterm_ev,
                "delta_total_v_minus_n_mev": 1000.0 * result.delta_total_ev,
            }
        )
        origin_payload[label] = {
            "chemical_potential": _chemical_potential_dict(result.chemical_potential),
            "normal_eigensystem": {
                "dimension": int(eigensystems[label].eigenvalues_ev.size),
                "metric_orthonormality_max_abs": eigensystems[
                    label
                ].metric_orthonormality_max_abs,
                "residual_max_abs_ev": eigensystems[label].residual_max_abs_ev,
            },
            "vortex": _free_energy_dict(result.vortex, vortex_file),
            "no_vortex": _free_energy_dict(result.no_vortex, no_vortex_file),
            "delta_qp_v_minus_n_ev": result.delta_quasiparticle_ev,
            "delta_counterterm_v_minus_n_ev": result.delta_counterterm_ev,
            "delta_total_v_minus_n_ev": result.delta_total_ev,
        }

    production_allowed = bool(validation["production_use_allowed"] and not failures)
    summary = {
        "kind": "pinning_algorithm_projected_production_v2",
        "schema_version": PRODUCTION_SCHEMA_VERSION,
        "system": str(config["system"]),
        "status": "passed" if not failures else "nonproduction_allowed",
        "production_use_allowed": production_allowed,
        "failures": failures,
        "method": {
            "normal_problem": "H C = S C E with C^dagger S C = I",
            "chemical_potential": "projected Fermi-Dirac occupancy",
            "cutoff_policy": "minimum target-count absolute-energy extent over all origins",
            "cutoff_inclusion_tolerance_ev": CUTOFF_INCLUSION_TOLERANCE_EV,
            "pairing_projection": "Delta_p = C^dagger Delta C*",
            "bdg": "exact dense projected reduced-spin-singlet block",
            "quasiparticle_convention": "-0.5 * Tr|H_BdG|",
            "counterterm": "inv_g(Ec) * ||Delta_p||_F^2",
            "target_count": target_count,
            "common_cutoff_ev": common_cutoff,
            "delta0_ev": delta0,
            "pairing_scope": PAIRING_SCOPE,
        },
        "provenance": dict(config["provenance"]),
        "input_files": records,
        "origins": origin_payload,
        "observables": {
            "pinned_origin": pinned_label,
            "reference_origin": reference_label,
            "near_origin": near_label,
            "u_pinning_qp_mev": 1000.0 * components["quasiparticle_ev"],
            "u_pinning_counterterm_mev": 1000.0 * components["counterterm_ev"],
            "u_pinning_total_mev": 1000.0 * components["total_ev"],
            "u_local_pinned_minus_near_mev": local_energy_mev,
            "near_distance_angstrom": distance,
            "point_force_pn": point_force_pn,
            "line_length_angstrom": line_length,
            "line_force_n_per_m": line_force_n_per_m,
        },
        "origin_free_energies_csv": str(output / "origin_free_energies.csv"),
    }
    _write_csv(output / "origin_free_energies.csv", rows)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if failures and not allow_nonproduction:
        formatted = "\n".join(f"- {item}" for item in failures)
        raise RuntimeError(
            "Production numerical validation failed after writing summary.json:\n"
            f"{formatted}"
        )
    return summary
