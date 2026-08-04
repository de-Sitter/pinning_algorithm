from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def project_bloch_cross_overlap(
    paw_bloch_overlap_defect_clean: np.ndarray,
    defect_wannier_gauge: np.ndarray,
    clean_wannier_gauge: np.ndarray,
) -> np.ndarray:
    """Project M_dc(k) into independent clean/defect Wannier bases.

    ``M_dc = <psi_defect|psi_clean>`` and the returned matrix is
    ``S_dc = U_defect^dagger M_dc U_clean``.  The two Wannier subspaces need
    not be identical; the Bloch-wave PAW overlap supplies the common inner
    product needed to define their cross metric.
    """

    m_dc = np.asarray(paw_bloch_overlap_defect_clean, dtype=np.complex128)
    u_defect = np.asarray(defect_wannier_gauge, dtype=np.complex128)
    u_clean = np.asarray(clean_wannier_gauge, dtype=np.complex128)
    if m_dc.ndim != 2 or u_defect.ndim != 2 or u_clean.ndim != 2:
        raise ValueError("M_dc and both Wannier gauges must be two-dimensional.")
    if m_dc.shape != (u_defect.shape[0], u_clean.shape[0]):
        raise ValueError(
            f"M_dc shape {m_dc.shape} is incompatible with U_defect "
            f"{u_defect.shape} and U_clean {u_clean.shape}."
        )
    values = u_defect.conjugate().T @ m_dc @ u_clean
    if not np.all(np.isfinite(values)):
        raise ValueError("Projected S_dc contains non-finite values.")
    return np.asarray(values, dtype=np.complex128)


def project_cross_overlap_all_k(
    paw_bloch_overlap_defect_clean: np.ndarray,
    defect_wannier_gauge: np.ndarray,
    clean_wannier_gauge: np.ndarray,
) -> np.ndarray:
    m_dc = np.asarray(paw_bloch_overlap_defect_clean, dtype=np.complex128)
    u_defect = np.asarray(defect_wannier_gauge, dtype=np.complex128)
    u_clean = np.asarray(clean_wannier_gauge, dtype=np.complex128)
    if m_dc.ndim != 3 or u_defect.ndim != 3 or u_clean.ndim != 3:
        raise ValueError("All-k overlap and gauge arrays must be three-dimensional.")
    if not (m_dc.shape[0] == u_defect.shape[0] == u_clean.shape[0]):
        raise ValueError("M_dc and Wannier gauges use different k-point counts.")
    return np.asarray(
        [
            project_bloch_cross_overlap(m_dc[index], u_defect[index], u_clean[index])
            for index in range(m_dc.shape[0])
        ],
        dtype=np.complex128,
    )


def cross_overlap_to_real_space(
    s_dc_by_k: np.ndarray,
    kpoints_lattice: np.ndarray,
    translations: np.ndarray,
) -> np.ndarray:
    """Inverse Fourier transform to S_dc(R)=<w_defect,0|w_clean,R>."""

    values = np.asarray(s_dc_by_k, dtype=np.complex128)
    kpoints = np.asarray(kpoints_lattice, dtype=float)
    realspace = np.asarray(translations, dtype=int)
    if values.ndim != 3:
        raise ValueError("s_dc_by_k must have shape (nk, ndefect, nclean).")
    if kpoints.shape != (values.shape[0], 3):
        if kpoints.shape == (3, values.shape[0]):
            kpoints = kpoints.T
        else:
            raise ValueError("kpoints_lattice must have shape (nk,3) or (3,nk).")
    if realspace.ndim != 2 or realspace.shape[1] != 3:
        raise ValueError("translations must have shape (nR,3).")
    phase = np.exp(-2.0j * np.pi * (realspace @ kpoints.T)) / float(values.shape[0])
    return np.asarray(np.einsum("rk,kij->rij", phase, values), dtype=np.complex128)


def _load(path: Path, key: str | None) -> np.ndarray:
    if path.suffix == ".npy":
        return np.asarray(np.load(path, allow_pickle=False))
    if path.suffix != ".npz":
        raise ValueError(f"Unsupported array file {path}; use .npy or .npz.")
    archive = np.load(path, allow_pickle=False)
    if key is None:
        if len(archive.files) != 1:
            raise ValueError(f"{path} contains {archive.files}; provide an explicit key.")
        key = archive.files[0]
    return np.asarray(archive[key])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Project strict PAW Bloch cross overlaps into clean/defect Wannier bases."
    )
    parser.add_argument("--m-dc", type=Path, required=True)
    parser.add_argument("--m-key")
    parser.add_argument(
        "--paw-provenance",
        type=Path,
        required=True,
        help="JSON proving that M_dc is a same-gauge all-electron PAW overlap.",
    )
    parser.add_argument("--defect-u", type=Path, required=True)
    parser.add_argument("--defect-u-key")
    parser.add_argument("--defect-basis-id", required=True)
    parser.add_argument("--clean-u", type=Path, required=True)
    parser.add_argument("--clean-u-key")
    parser.add_argument("--clean-basis-id", required=True)
    parser.add_argument("--kpoints", type=Path, required=True)
    parser.add_argument("--translations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gauge-orthonormality-tolerance", type=float, default=1.0e-8)
    args = parser.parse_args()
    if not str(args.defect_basis_id).strip() or not str(args.clean_basis_id).strip():
        raise ValueError("defect-basis-id and clean-basis-id must be non-empty.")

    paw_provenance_path = args.paw_provenance.resolve()
    paw_provenance = json.loads(paw_provenance_path.read_text(encoding="utf-8"))
    required_provenance = {
        "production_use_allowed": True,
        "paw_all_electron": True,
        "same_wavefunction_gauge": True,
        "matrix_definition": "M_dc(k)=<psi_defect(k)|psi_clean(k)>_PAW_all_electron",
    }
    for key, expected in required_provenance.items():
        if paw_provenance.get(key) != expected:
            raise ValueError(
                f"PAW provenance has {key}={paw_provenance.get(key)!r}; "
                f"required {expected!r}."
            )
    m_dc = _load(args.m_dc.resolve(), args.m_key)
    u_defect = _load(args.defect_u.resolve(), args.defect_u_key)
    u_clean = _load(args.clean_u.resolve(), args.clean_u_key)
    kpoints = _load(args.kpoints.resolve(), None)
    translations = _load(args.translations.resolve(), None)
    tolerance = float(args.gauge_orthonormality_tolerance)
    if tolerance <= 0.0:
        raise ValueError("gauge-orthonormality-tolerance must be positive.")
    gauge_errors: dict[str, float] = {}
    for label, gauge in (("defect", u_defect), ("clean", u_clean)):
        identity = np.eye(gauge.shape[2], dtype=np.complex128)
        error = max(
            float(np.max(np.abs(value.conjugate().T @ value - identity))) for value in gauge
        )
        gauge_errors[label] = error
        if error > tolerance:
            raise ValueError(
                f"{label} Wannier gauge is not column-orthonormal: {error:.6e} > "
                f"{tolerance:.6e}."
            )
    s_k = project_cross_overlap_all_k(m_dc, u_defect, u_clean)
    s_r = cross_overlap_to_real_space(s_k, kpoints, translations)
    singular_values = np.linalg.svd(s_k, compute_uv=False)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "s_dc_k.npy", s_k)
    np.save(output / "s_dc_r.npy", s_r)
    np.save(output / "s_dc_singular_values_k.npy", singular_values)
    summary = {
        "kind": "strict_paw_cross_overlap_wannier_projection_v2",
        "status": "passed",
        "production_use_allowed": True,
        "formula": "S_dc(k)=U_defect(k)^dagger M_dc(k) U_clean(k)",
        "realspace_definition": "S_dc(R)=<w_defect,0|w_clean,R>",
        "defect_basis_id": str(args.defect_basis_id),
        "clean_basis_id": str(args.clean_basis_id),
        "paw_provenance": str(paw_provenance_path),
        "gauge_orthonormality_max_abs": gauge_errors,
        "shapes": {
            "m_dc": list(m_dc.shape),
            "u_defect": list(u_defect.shape),
            "u_clean": list(u_clean.shape),
            "s_dc_k": list(s_k.shape),
            "s_dc_r": list(s_r.shape),
        },
        "singular_values": {
            "min": float(np.min(singular_values)),
            "max": float(np.max(singular_values)),
            "mean": float(np.mean(singular_values)),
        },
        "outputs": {
            "s_dc_k": str(output / "s_dc_k.npy"),
            "s_dc_r": str(output / "s_dc_r.npy"),
            "singular_values": str(output / "s_dc_singular_values_k.npy"),
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
