from __future__ import annotations

from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pytest

from pinning_algorithm.paw_aug_integrals import radial_metric_matrix
from pinning_algorithm.cross_overlap import (
    cross_overlap_to_real_space,
    project_cross_overlap_all_k,
)
from pinning_algorithm.paw_cproj_backend_io import (
    AUTHOR_CPROJ_ENDIAN_MARK,
    AUTHOR_CPROJ_HEADER_I4_COUNT,
    read_paw_cproj_binary,
)
from pinning_algorithm.paw_delta import apply_home_cell_shifts, raw_band_indices
from pinning_algorithm import paw_delta_reduce, paw_delta_rotate
from pinning_algorithm.paw_pairing import (
    BOHR_TO_ANGSTROM,
    build_species_operator_quadrature,
    bvk_phase_unitarity_error,
    centered_bvk_translations,
    project_bloch_projectors_to_bvk_wannier,
)
from pinning_algorithm.paw_potcar_radial import PawRadialDataset
from pinning_algorithm.paw_same_center_reconstruction import expand_qion_to_lm


def _dataset() -> PawRadialDataset:
    radial_count = 9
    radial = np.exp(np.linspace(np.log(1.0e-3), np.log(4.0), radial_count))
    pseudo = np.column_stack((radial * np.exp(-radial), radial**2 * np.exp(-radial)))
    delta = np.column_stack(
        (0.2 * radial * np.exp(-2.0 * radial), -0.1 * radial**2 * np.exp(-radial))
    )
    return PawRadialDataset(
        index=0,
        species="X",
        nmax=radial_count,
        psdmax=2.0,
        projector_l=np.asarray([0, 1], dtype=int),
        qpaw_l0=np.zeros((2, 2)),
        qato=np.zeros((2, 2)),
        radial_grid=radial,
        wps=pseudo,
        wae=pseudo + delta,
    )


def test_constant_paw_operator_reproduces_qion_lm() -> None:
    dataset = _dataset()
    quadrature = build_species_operator_quadrature(dataset, n_mu=8, n_phi=16)
    actual = quadrature.operator_matrix(np.ones(quadrature.npoints))
    expected = expand_qion_to_lm(
        dataset.projector_l,
        radial_metric_matrix(dataset, kind="ae_minus_ps"),
    )
    np.testing.assert_allclose(actual, expected, atol=2.0e-12, rtol=2.0e-12)
    np.testing.assert_allclose(
        np.max(np.linalg.norm(quadrature.relative_coordinates_angstrom, axis=1)),
        np.max(dataset.radial_grid) * BOHR_TO_ANGSTROM,
        atol=1.0e-14,
    )


def test_bvk_phase_and_projector_transform_obey_parseval() -> None:
    rng = np.random.default_rng(20260720)
    values = np.asarray([-1.0 / 3.0, 0.0, 1.0 / 3.0])
    kpoints = np.asarray([(x, y, 0.0) for x in values for y in values], dtype=float).T
    translations = centered_bvk_translations((3, 3, 1))
    assert bvk_phase_unitarity_error(kpoints, translations) < 1.0e-14
    nk = kpoints.shape[1]
    cproj = [rng.normal(size=(5, 7)) + 1j * rng.normal(size=(5, 7)) for _ in range(nk)]
    included = [np.asarray([0, 2, 3, 6], dtype=int) for _ in range(nk)]
    combined = [rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3)) for _ in range(nk)]
    projected_k = [c[:, bands] @ coeff for c, bands, coeff in zip(cproj, included, combined)]
    projected_t = project_bloch_projectors_to_bvk_wannier(
        cproj_by_k=cproj,
        included_bands_by_k=included,
        combined_coefficients_by_k=combined,
        kpoints_lattice=kpoints,
        translations=translations,
    )
    lhs = sum(value.conjugate().T @ value for value in projected_t)
    rhs = sum(value.conjugate().T @ value for value in projected_k) / float(nk)
    np.testing.assert_allclose(lhs, rhs, atol=2.0e-13, rtol=2.0e-13)


def test_raw_band_mapping_and_home_cell_phase() -> None:
    compact = np.asarray([0, 1, 983], dtype=np.int64)
    np.testing.assert_array_equal(
        raw_band_indices(compact, raw_band_offset=72, raw_band_count=1056),
        np.asarray([72, 73, 1055]),
    )
    combined = np.asarray(
        [[1.0 + 2.0j, 3.0 - 1.0j], [-2.0j, 0.5 + 0.25j]], dtype=np.complex128
    )
    actual = apply_home_cell_shifts(
        combined,
        kpoint_lattice=np.asarray([0.5, 0.25, 0.0]),
        home_shifts=np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.int64),
    )
    np.testing.assert_allclose(actual, combined * np.asarray([-1.0, -1.0j])[None, :])


def test_author_cproj_reader_trims_storage_padding(tmp_path: Path) -> None:
    path = tmp_path / "PIN_CPROJ_SET1.bin"
    nspin, nk, nband, storage_npro, physical_npro = 1, 2, 3, 4, 3
    header = np.asarray(
        [
            1,
            AUTHOR_CPROJ_HEADER_I4_COUNT,
            1,
            1,
            nspin,
            nk,
            nband,
            storage_npro,
            physical_npro,
            1,
            nband,
            nband,
            0,
            1,
            1,
            AUTHOR_CPROJ_ENDIAN_MARK,
        ],
        dtype="<i4",
    )
    values = np.zeros((nspin, nk, nband, storage_npro), dtype=np.complex128)
    values[..., :physical_npro] = (
        np.arange(nspin * nk * nband * physical_npro).reshape(
            nspin, nk, nband, physical_npro
        )
        + 1.0j
    )
    pairs = np.empty(values.shape + (2,), dtype="<f8")
    pairs[..., 0] = values.real
    pairs[..., 1] = values.imag
    with path.open("wb") as stream:
        stream.write(b"PINCPR01")
        stream.write(header.tobytes())
        stream.write(pairs.tobytes())

    result = read_paw_cproj_binary(path)
    assert result.npro == physical_npro
    assert result.storage_npro == storage_npro
    for k_index in range(nk):
        block = result.block_by_spin_k_set(1, k_index + 1, 1)
        np.testing.assert_allclose(block.matrix, values[0, k_index, :, :physical_npro].T)


def test_cross_overlap_projection_accepts_independent_wannier_subspaces() -> None:
    rng = np.random.default_rng(8107)
    nk, nband_defect, nband_clean = 3, 6, 7
    nwann_defect, nwann_clean = 4, 5
    m_dc = rng.normal(size=(nk, nband_defect, nband_clean)) + 1.0j * rng.normal(
        size=(nk, nband_defect, nband_clean)
    )
    u_defect = rng.normal(size=(nk, nband_defect, nwann_defect)) + 1.0j * rng.normal(
        size=(nk, nband_defect, nwann_defect)
    )
    u_clean = rng.normal(size=(nk, nband_clean, nwann_clean)) + 1.0j * rng.normal(
        size=(nk, nband_clean, nwann_clean)
    )
    projected = project_cross_overlap_all_k(m_dc, u_defect, u_clean)
    assert projected.shape == (nk, nwann_defect, nwann_clean)
    np.testing.assert_allclose(
        projected[1],
        u_defect[1].conjugate().T @ m_dc[1] @ u_clean[1],
    )

    kpoints = np.asarray([[0.0, 0.0, 0.0], [1.0 / 3.0, 0.0, 0.0], [2.0 / 3.0, 0.0, 0.0]])
    translations = np.asarray([[0, 0, 0], [1, 0, 0], [-1, 0, 0]])
    realspace = cross_overlap_to_real_space(projected, kpoints, translations)
    reconstructed = np.asarray(
        [
            sum(
                np.exp(2.0j * np.pi * np.dot(kpoint, translation)) * realspace[r_index]
                for r_index, translation in enumerate(translations)
            )
            for kpoint in kpoints
        ]
    )
    np.testing.assert_allclose(reconstructed, projected, atol=2.0e-12)


def test_paw_translation_reduction_and_generic_origin_rotation(
    tmp_path: Path, monkeypatch
) -> None:
    dimension = 3
    partials = tmp_path / "partials"
    partials.mkdir()
    profiles = [
        {"name": "no_vortex"},
        {"name": "origin_0_0_vortex"},
        {"name": "origin_2_2_vortex"},
    ]
    pairings = np.asarray(
        [
            np.diag([0.004, 0.005, 0.006]),
            np.diag([0.003, 0.004, 0.005]),
            np.array([[0.004, 0.0002, 0.0], [0.0002, 0.0045, 0.0], [0.0, 0.0, 0.005]]),
        ],
        dtype=np.complex128,
    )
    translations = [[0, 0, 0], [1, 0, 0]]
    for index, translation in enumerate(translations):
        metadata = {
            "kind": "paw_complete_unk_delta_bvk_translation_v1",
            "basis_id": "synthetic-localized-basis",
            "translation_index": index,
            "translation_lattice": translation,
            "bvk_translations": translations,
            "bvk_phase_unitarity_max_abs": 0.0,
            "grid_dimensions": [2, 2, 1],
            "num_grid_points": 4,
            "num_wannier": dimension,
            "num_bands": 4,
            "raw_band_offset_zero_based": 0,
            "num_kpoints": 2,
            "mp_grid": [2, 1, 1],
            "profile_hash": "shared-profile-hash",
            "profiles": profiles,
            "home_cell_gauge": {"mode": "checkpoint_native"},
            "lowdin_applied": False,
            "cproj_metadata": {"nspin": 1, "nk": 2, "nb_write": 4},
            "quadrature_checks": [],
            "amplitude_gates": {
                "smooth_overlap_max_abs": 0.5,
                "smooth_overlap_limit": 10.0,
                "smooth_pairing_max_abs_ev": 0.003,
                "smooth_pairing_limit_ev": 1.0,
                "status": "passed",
            },
            "inputs": {
                "checkpoint": {"path": "/synthetic/wannier90.chk", "sha256": "a"},
                "home_shifts": None,
                "cproj": {"path": "/synthetic/PIN_CPROJ_SET1.bin", "size": 1},
                "poscar": {"path": "/synthetic/POSCAR", "sha256": "b"},
                "potcar": {"path": "/synthetic/POTCAR", "sha256": "c"},
                "profiles": {"path": "/synthetic/profiles.json", "sha256": "d"},
                "unk_files": [
                    {"path": "/synthetic/UNK00002.1", "size": 2},
                    {"path": "/synthetic/UNK00001.1", "size": 2},
                ],
            },
        }
        np.savez_compressed(
            partials / f"translation_{index:03d}.npz",
            metadata_json=np.asarray(json.dumps(metadata)),
            smooth_overlap=0.5 * np.eye(dimension, dtype=np.complex128),
            norm_augmentation=np.zeros((dimension, dimension), dtype=np.complex128),
            smooth_pairing=0.5 * pairings,
            pairing_augmentation=np.zeros_like(pairings),
        )

    localized = tmp_path / "localized"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pinning-paw-delta-reduce",
            "--partial-dir",
            str(partials),
            "--output-dir",
            str(localized),
        ],
    )
    paw_delta_reduce.main()
    reduction = json.loads((localized / "summary.json").read_text())
    assert reduction["production_use_allowed"] is True
    assert (localized / "origin_2_2" / "vortex_delta_ae_ev.npy").is_file()

    q = np.asarray(
        [[np.cos(0.2), np.sin(0.2), 0.0], [-np.sin(0.2), np.cos(0.2), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.complex128,
    )
    q_path = tmp_path / "q.npy"
    np.save(q_path, q)
    gauge_summary_path = tmp_path / "gauge_summary.json"
    gauge_summary_path.write_text(
        json.dumps(
            {
                "kind": "boundary_hamiltonian_mismatch_only_global_gauge_v2",
                "status": "passed",
                "production_use_allowed": True,
                "converged": True,
                "regularizer": None,
                "localized_basis_id": "synthetic-localized-basis",
                "clean_host_basis_id": "synthetic-clean-host-basis",
                "final_basis_id": "synthetic-final-basis",
                "objective_before_ev2": 2.0,
                "objective_after_ev2": 1.0,
                "unitary_sha256": hashlib.sha256(q_path.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    final = tmp_path / "final"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pinning-paw-delta-rotate",
            "--input-dir",
            str(localized),
            "--global-gauge",
            str(q_path),
            "--gauge-summary",
            str(gauge_summary_path),
            "--output-dir",
            str(final),
        ],
    )
    paw_delta_rotate.main()
    rotation = json.loads((final / "summary.json").read_text())
    assert rotation["production_use_allowed"] is True
    assert set(rotation["cases"]) == {
        "no_vortex",
        "origin_0_0_vortex",
        "origin_2_2_vortex",
    }
    actual = np.load(final / "origin_2_2" / "vortex_delta_ae_ev.npy")
    np.testing.assert_allclose(actual, q.conjugate().T @ pairings[2] @ q.conjugate())

    inconsistent = partials / "translation_001.npz"
    with np.load(inconsistent, allow_pickle=False) as archive:
        inconsistent_metadata = json.loads(str(archive["metadata_json"].item()))
        matrices = {key: np.asarray(archive[key]) for key in archive.files if key != "metadata_json"}
    inconsistent_metadata["inputs"]["potcar"]["sha256"] = "different"
    np.savez_compressed(
        inconsistent,
        metadata_json=np.asarray(json.dumps(inconsistent_metadata)),
        **matrices,
    )
    rejected = tmp_path / "rejected"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pinning-paw-delta-reduce",
            "--partial-dir",
            str(partials),
            "--output-dir",
            str(rejected),
        ],
    )
    with pytest.raises(SystemExit):
        paw_delta_reduce.main()
    rejection = json.loads((rejected / "summary.json").read_text())
    assert rejection["production_use_allowed"] is False
    assert any("POTCAR" in failure for failure in rejection["failures"])
