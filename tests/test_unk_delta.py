from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from pinning_algorithm.unk_delta import (
    PairingProfile,
    compute_buffered,
    compute_shard,
    output_to_raw_grid_indices,
    raw_grid_fractional_coordinates,
    raw_to_output_grid_indices,
    read_wannier_checkpoint,
    reconstruct_points,
    reduce_partials,
    validate_bvk_pseudo_overlap,
)


def _write_record(handle: object, payload: bytes) -> None:
    marker = struct.pack("<i", len(payload))
    handle.write(marker)  # type: ignore[attr-defined]
    handle.write(payload)  # type: ignore[attr-defined]
    handle.write(marker)  # type: ignore[attr-defined]


def _fortran_bytes(values: np.ndarray, dtype: str) -> bytes:
    return np.asarray(values, dtype=dtype).ravel(order="F").tobytes()


def _unitary(rng: np.random.Generator, size: int) -> np.ndarray:
    raw = rng.normal(size=(size, size)) + 1.0j * rng.normal(size=(size, size))
    q, r = np.linalg.qr(raw)
    phases = np.diag(r)
    return q * (phases / np.abs(phases)).conjugate()[None, :]


def _make_synthetic_inputs(root: Path) -> dict[str, object]:
    rng = np.random.default_rng(73129)
    num_bands = 4
    num_wannier = 3
    num_kpoints = 2
    dimensions = (4, 3, 2)
    num_grid = int(np.prod(dimensions))
    lattice = np.asarray(
        [[5.1, 0.2, 0.0], [0.1, 4.8, 0.0], [0.0, 0.0, 6.3]], dtype=np.float64
    )
    reciprocal = 2.0 * np.pi * np.linalg.inv(lattice).T
    kpoints = np.asarray([[0.0, 0.5], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    lwindow = np.asarray(
        [[True, False], [True, True], [True, True], [False, True]], dtype=bool
    )
    ndimwin = np.sum(lwindow, axis=0).astype(np.int32)
    uopt = np.zeros((num_bands, num_wannier, num_kpoints), dtype=np.complex128)
    u_matrix = np.empty(
        (num_wannier, num_wannier, num_kpoints), dtype=np.complex128
    )
    for kpoint in range(num_kpoints):
        uopt[: num_wannier, :, kpoint] = _unitary(rng, num_wannier)
        u_matrix[:, :, kpoint] = _unitary(rng, num_wannier)

    checkpoint = root / "wannier90.chk"
    with checkpoint.open("wb") as handle:
        _write_record(handle, b"synthetic checkpoint".ljust(33))
        _write_record(handle, struct.pack("<i", num_bands))
        _write_record(handle, struct.pack("<i", 0))
        _write_record(handle, b"")
        _write_record(handle, _fortran_bytes(lattice, "<f8"))
        _write_record(handle, _fortran_bytes(reciprocal, "<f8"))
        _write_record(handle, struct.pack("<i", num_kpoints))
        _write_record(handle, np.asarray((2, 1, 1), dtype="<i4").tobytes())
        _write_record(handle, _fortran_bytes(kpoints, "<f8"))
        _write_record(handle, struct.pack("<i", 1))
        _write_record(handle, struct.pack("<i", num_wannier))
        _write_record(handle, b"postwann".ljust(20))
        _write_record(handle, struct.pack("<i", 1))
        _write_record(handle, struct.pack("<d", 0.0))
        _write_record(handle, _fortran_bytes(lwindow.astype(np.int32), "<i4"))
        _write_record(handle, _fortran_bytes(ndimwin, "<i4"))
        _write_record(handle, _fortran_bytes(uopt, "<c16"))
        _write_record(handle, _fortran_bytes(u_matrix, "<c16"))

    unk_directory = root / "unk"
    unk_directory.mkdir()
    periodic_values: list[np.ndarray] = []
    for kpoint in range(num_kpoints):
        values = rng.normal(size=(num_bands, num_grid)) + 1.0j * rng.normal(
            size=(num_bands, num_grid)
        )
        periodic_values.append(values)
        path = unk_directory / f"UNK{kpoint + 1:05d}.1"
        with path.open("wb") as handle:
            _write_record(
                handle,
                struct.pack("<5i", *dimensions, kpoint + 1, num_bands),
            )
            for band in range(num_bands):
                _write_record(handle, np.asarray(values[band], dtype="<c16").tobytes())

    return {
        "checkpoint": checkpoint,
        "unk_directory": unk_directory,
        "dimensions": dimensions,
        "lattice": lattice,
        "kpoints": kpoints,
        "lwindow": lwindow,
        "ndimwin": ndimwin,
        "uopt": uopt,
        "u_matrix": u_matrix,
        "periodic_values": periodic_values,
        "num_grid": num_grid,
    }


def _reference_wannier(inputs: dict[str, object], output_indices: np.ndarray) -> np.ndarray:
    dimensions = inputs["dimensions"]
    raw_indices = output_to_raw_grid_indices(output_indices, dimensions)  # type: ignore[arg-type]
    fractions = raw_grid_fractional_coordinates(raw_indices, dimensions)  # type: ignore[arg-type]
    values = np.zeros((output_indices.size, 3), dtype=np.complex128)
    lwindow = inputs["lwindow"]
    ndimwin = inputs["ndimwin"]
    uopt = inputs["uopt"]
    u_matrix = inputs["u_matrix"]
    periodic_values = inputs["periodic_values"]
    kpoints = inputs["kpoints"]
    for kpoint in range(2):
        included = np.flatnonzero(lwindow[:, kpoint])  # type: ignore[index]
        combined = (
            uopt[: ndimwin[kpoint], :, kpoint]  # type: ignore[index]
            @ u_matrix[:, :, kpoint]  # type: ignore[index]
        )
        periodic = periodic_values[kpoint][np.ix_(included, raw_indices)].T  # type: ignore[index]
        phase = np.exp(2.0j * np.pi * (fractions @ kpoints[:, kpoint]))  # type: ignore[index]
        values += (periodic @ combined) * phase[:, None]
    return values / 2.0


def test_checkpoint_unk_reconstruction_matches_wannier90_loop(tmp_path: Path) -> None:
    inputs = _make_synthetic_inputs(tmp_path)
    checkpoint = read_wannier_checkpoint(inputs["checkpoint"])  # type: ignore[arg-type]
    assert checkpoint.num_bands == 4
    assert checkpoint.num_wannier == 3
    np.testing.assert_array_equal(checkpoint.ndimwin, [3, 3])

    output_indices = np.asarray([0, 1, 3, 4, 7, 11, 17, 23], dtype=np.int64)
    direct, header = reconstruct_points(
        inputs["checkpoint"],  # type: ignore[arg-type]
        inputs["unk_directory"],  # type: ignore[arg-type]
        output_indices,
        np.arange(3, dtype=np.int64),
        io_backend="pread",
    )
    expected = _reference_wannier(inputs, output_indices)
    assert header.dimensions == inputs["dimensions"]
    np.testing.assert_allclose(direct, expected, rtol=2.0e-14, atol=2.0e-14)

    raw = output_to_raw_grid_indices(output_indices, header.dimensions)
    np.testing.assert_array_equal(
        raw_to_output_grid_indices(raw, header.dimensions), output_indices
    )


def test_bvk_overlap_uses_cell_average_metric_and_exact_checkpoint_metric(
    tmp_path: Path,
) -> None:
    inputs = _make_synthetic_inputs(tmp_path)
    result = validate_bvk_pseudo_overlap(
        checkpoint_path=inputs["checkpoint"],  # type: ignore[arg-type]
        unk_directory=inputs["unk_directory"],  # type: ignore[arg-type]
        output_directory=tmp_path / "bvk_overlap",
        io_backend="pread",
    )

    checkpoint = read_wannier_checkpoint(inputs["checkpoint"])  # type: ignore[arg-type]
    expected = np.zeros((3, 3), dtype=np.complex128)
    for kpoint in range(2):
        included, combined = checkpoint.combined_coefficients(
            kpoint, np.arange(3, dtype=np.int64)
        )
        periodic = inputs["periodic_values"][kpoint][included, :].T  # type: ignore[index]
        transformed = periodic @ combined
        expected += (transformed.conjugate().T @ transformed) / (
            float(inputs["num_grid"]) * 2.0
        )

    np.testing.assert_allclose(
        np.load(tmp_path / "bvk_overlap" / "bvk_pseudo_overlap.npy"),
        expected,
        rtol=2.0e-14,
        atol=2.0e-14,
    )
    np.testing.assert_allclose(
        np.load(tmp_path / "bvk_overlap" / "checkpoint_metric_overlap.npy"),
        np.eye(3),
        rtol=2.0e-14,
        atol=2.0e-14,
    )
    payload = json.loads(result.read_text())
    assert payload["mp_grid"] == [2, 1, 1]
    assert payload["checkpoint_metric_stats"]["identity_max_abs"] < 2.0e-14
    assert "1/Ngrid" in payload["normalization"]


def test_sharded_compute_and_reduce_match_single_rank(tmp_path: Path) -> None:
    inputs = _make_synthetic_inputs(tmp_path)
    profiles = [
        PairingProfile(
            name="no_vortex",
            mode="no_vortex",
            delta0_ev=0.0055,
            impurity_center_xy_angstrom=(0.0, 0.0),
        ),
        PairingProfile(
            name="vortex",
            mode="vortex",
            delta0_ev=0.0055,
            impurity_center_xy_angstrom=(0.2, -0.1),
            impurity_strength=0.7,
            impurity_length_angstrom=1.3,
            vortex_center_xy_angstrom=(1.1, 0.9),
            coherence_length_angstrom=2.4,
        ),
    ]
    profile_hash = "synthetic-profile-hash"
    single_partial = tmp_path / "single_partial"
    compute_shard(
        checkpoint_path=inputs["checkpoint"],  # type: ignore[arg-type]
        unk_directory=inputs["unk_directory"],  # type: ignore[arg-type]
        profiles=profiles,
        profile_hash=profile_hash,
        partial_directory=single_partial,
        rank=0,
        world_size=1,
        chunk_points=5,
        io_backend="pread",
        progress_every=0,
    )
    with pytest.raises(ValueError, match="Refusing to reduce"):
        reduce_partials(
            partial_directory=single_partial,
            output_directory=tmp_path / "rejected_result",
        )
    single_summary = reduce_partials(
        partial_directory=single_partial,
        output_directory=tmp_path / "single_result",
        allow_incomplete_pseudo_grid_diagnostic=True,
    )

    sharded_partial = tmp_path / "sharded_partial"
    for rank in range(2):
        compute_shard(
            checkpoint_path=inputs["checkpoint"],  # type: ignore[arg-type]
            unk_directory=inputs["unk_directory"],  # type: ignore[arg-type]
            profiles=profiles,
            profile_hash=profile_hash,
            partial_directory=sharded_partial,
            rank=rank,
            world_size=2,
            chunk_points=4,
            io_backend="mmap",
            progress_every=0,
        )
    sharded_summary = reduce_partials(
        partial_directory=sharded_partial,
        output_directory=tmp_path / "sharded_result",
        allow_incomplete_pseudo_grid_diagnostic=True,
    )

    buffered_partial = tmp_path / "buffered_partial"
    compute_buffered(
        checkpoint_path=inputs["checkpoint"],  # type: ignore[arg-type]
        unk_directory=inputs["unk_directory"],  # type: ignore[arg-type]
        profiles=profiles,
        profile_hash=profile_hash,
        partial_directory=buffered_partial,
        chunk_points=6,
        io_backend="pread",
        progress_every=0,
    )
    buffered_summary = reduce_partials(
        partial_directory=buffered_partial,
        output_directory=tmp_path / "buffered_result",
        allow_incomplete_pseudo_grid_diagnostic=True,
    )

    threaded_partial = tmp_path / "threaded_partial"
    compute_buffered(
        checkpoint_path=inputs["checkpoint"],  # type: ignore[arg-type]
        unk_directory=inputs["unk_directory"],  # type: ignore[arg-type]
        profiles=profiles,
        profile_hash=profile_hash,
        partial_directory=threaded_partial,
        chunk_points=6,
        io_backend="pread",
        matrix_workers=2,
        progress_every=0,
    )
    threaded_summary = reduce_partials(
        partial_directory=threaded_partial,
        output_directory=tmp_path / "threaded_result",
        allow_incomplete_pseudo_grid_diagnostic=True,
    )

    single_payload = json.loads(single_summary.read_text())
    sharded_payload = json.loads(sharded_summary.read_text())
    buffered_payload = json.loads(buffered_summary.read_text())
    threaded_payload = json.loads(threaded_summary.read_text())
    assert single_payload["grid_complete"] is True
    assert sharded_payload["grid_complete"] is True
    assert buffered_payload["grid_complete"] is True
    assert threaded_payload["grid_complete"] is True
    assert buffered_payload["input_coverage_complete"] is True
    assert threaded_payload["input_coverage_complete"] is True
    assert buffered_payload["physical_input_complete"] is False
    assert threaded_payload["physical_input_complete"] is False
    assert buffered_payload["production_use_allowed"] is False
    assert buffered_payload["diagnostic_override_used"] is True
    assert buffered_payload["integration_domain"]["required_bvk_cells"] == 2
    assert buffered_payload["integration_domain"]["bvk_domain_complete"] is False
    assert buffered_payload["paw_one_centre_pairing_augmentation_included"] is False
    assert len(buffered_payload["production_blockers"]) == 2
    with np.load(
        threaded_partial / "partial_rank_00000_of_00001.npz",
        allow_pickle=False,
    ) as threaded_npz:
        threaded_metadata = json.loads(str(threaded_npz["metadata_json"].item()))
    assert threaded_metadata["matrix_workers"] == 2
    np.testing.assert_allclose(
        np.load(tmp_path / "single_result" / "overlap_basis.npy"),
        np.load(tmp_path / "sharded_result" / "overlap_basis.npy"),
        rtol=3.0e-14,
        atol=3.0e-14,
    )
    np.testing.assert_allclose(
        np.load(tmp_path / "single_result" / "overlap_basis.npy"),
        np.load(tmp_path / "buffered_result" / "overlap_basis.npy"),
        rtol=3.0e-14,
        atol=3.0e-14,
    )
    np.testing.assert_allclose(
        np.load(tmp_path / "buffered_result" / "overlap_basis.npy"),
        np.load(tmp_path / "threaded_result" / "overlap_basis.npy"),
        rtol=3.0e-14,
        atol=3.0e-14,
    )
    for name in ("no_vortex", "vortex"):
        np.testing.assert_allclose(
            np.load(
                tmp_path
                / "single_result"
                / "profiles"
                / name
                / "delta_lowdin_ev.npy"
            ),
            np.load(
                tmp_path
                / "sharded_result"
                / "profiles"
                / name
                / "delta_lowdin_ev.npy"
            ),
            rtol=2.0e-12,
            atol=2.0e-12,
        )
        np.testing.assert_allclose(
            np.load(
                tmp_path
                / "buffered_result"
                / "profiles"
                / name
                / "delta_lowdin_ev.npy"
            ),
            np.load(
                tmp_path
                / "threaded_result"
                / "profiles"
                / name
                / "delta_lowdin_ev.npy"
            ),
            rtol=2.0e-12,
            atol=2.0e-12,
        )
        np.testing.assert_allclose(
            np.load(
                tmp_path
                / "single_result"
                / "profiles"
                / name
                / "delta_lowdin_ev.npy"
            ),
            np.load(
                tmp_path
                / "buffered_result"
                / "profiles"
                / name
                / "delta_lowdin_ev.npy"
            ),
            rtol=2.0e-12,
            atol=2.0e-12,
        )
