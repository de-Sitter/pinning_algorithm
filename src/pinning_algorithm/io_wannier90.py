from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .models import Orbital, TightBindingModel
from .structures import CrystalStructure


def find_wannier_file(directory: str | Path, seedname: str, suffix: str) -> Path:
    candidate = Path(directory) / f"{seedname}{suffix}"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Missing Wannier90 file {candidate}.")


def read_wannier90_hr(path: str | Path) -> dict[tuple[int, int, int], np.ndarray]:
    """Read a Wannier90 ``*_hr.dat`` file.

    The parser supports the standard formatted real-space Hamiltonian.  The
    degeneracy list is used in the conventional way, dividing each R block by
    its Wigner-Seitz degeneracy.
    """

    hr_path = Path(path)
    lines = [line.strip() for line in hr_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < 4:
        raise ValueError(f"{hr_path} is too short to be a Wannier90 hr file.")
    norb = int(lines[1].split()[0])
    nrpts = int(lines[2].split()[0])

    degeneracies: list[int] = []
    cursor = 3
    while len(degeneracies) < nrpts:
        degeneracies.extend(int(item) for item in lines[cursor].split())
        cursor += 1
    degeneracies = degeneracies[:nrpts]

    expected_rows = nrpts * norb * norb
    data_lines = lines[cursor : cursor + expected_rows]
    if len(data_lines) != expected_rows:
        raise ValueError(f"{hr_path} has {len(data_lines)} matrix rows; expected {expected_rows}.")

    hoppings: dict[tuple[int, int, int], np.ndarray] = {}
    row_index = 0
    for r_index in range(nrpts):
        degeneracy = float(degeneracies[r_index])
        for _ in range(norb * norb):
            fields = data_lines[row_index].split()
            row_index += 1
            if len(fields) < 7:
                raise ValueError(f"Malformed hr row in {hr_path}: {' '.join(fields)!r}.")
            r_key = (int(fields[0]), int(fields[1]), int(fields[2]))
            row = int(fields[3]) - 1
            col = int(fields[4]) - 1
            value = (float(fields[5]) + 1j * float(fields[6])) / degeneracy
            if r_key not in hoppings:
                hoppings[r_key] = np.zeros((norb, norb), dtype=np.complex128)
            hoppings[r_key][row, col] = value
    return hoppings


def _centres_candidates(directory: Path, seedname: str) -> list[Path]:
    return [
        directory / f"{seedname}_centres.xyz",
        directory / f"{seedname}_centers.xyz",
        directory / "wannier90_centres.xyz",
        directory / "wannier90_centers.xyz",
    ]


def read_wannier_centres_xyz(path: str | Path, cell: np.ndarray, expected_count: int) -> np.ndarray:
    """Read Wannier centre coordinates from a ``*_centres.xyz`` file."""

    centre_path = Path(path)
    rows = [line.split() for line in centre_path.read_text(encoding="utf-8").splitlines()]
    cart_rows: list[list[float]] = []
    for fields in rows[2:]:
        if len(fields) < 4:
            continue
        label = fields[0].lower()
        if label not in {"x", "w", "wf", "wannier", "center", "centre"}:
            continue
        try:
            cart_rows.append([float(fields[1]), float(fields[2]), float(fields[3])])
        except ValueError:
            continue
    if len(cart_rows) < expected_count:
        numeric_rows: list[list[float]] = []
        for fields in rows[2:]:
            if len(fields) < 4:
                continue
            try:
                numeric_rows.append([float(fields[1]), float(fields[2]), float(fields[3])])
            except ValueError:
                continue
        cart_rows = numeric_rows
    if len(cart_rows) < expected_count:
        raise ValueError(
            f"{centre_path} contains {len(cart_rows)} usable centres; expected at least {expected_count}."
        )
    cart = np.asarray(cart_rows[:expected_count], dtype=float)
    return np.mod(cart @ np.linalg.inv(np.asarray(cell, dtype=float)), 1.0)


def _minimum_image_distances(frac_positions: np.ndarray, frac_point: np.ndarray, cell: np.ndarray) -> np.ndarray:
    delta = np.asarray(frac_positions, dtype=float) - np.asarray(frac_point, dtype=float)[None, :]
    delta -= np.rint(delta)
    return np.linalg.norm(delta @ np.asarray(cell, dtype=float), axis=1)


def _labels_for_atom(species: str, local_count: int, orbital_map: Mapping[str, Sequence[str]]) -> str:
    labels = list(orbital_map.get(species, ()))
    if local_count < len(labels):
        return str(labels[local_count])
    return f"orb{local_count}"


def _orbitals_from_centres(
    structure: CrystalStructure,
    centres_frac: np.ndarray,
    orbital_map: Mapping[str, Sequence[str]],
) -> tuple[Orbital, ...]:
    per_atom_counts = [0 for _ in range(structure.atom_count)]
    orbitals: list[Orbital] = []
    for centre in centres_frac:
        atom_index = int(np.argmin(_minimum_image_distances(structure.frac_positions, centre, structure.cell)))
        local_count = per_atom_counts[atom_index]
        per_atom_counts[atom_index] += 1
        orbitals.append(
            Orbital(
                atom_index=atom_index,
                frac_position=tuple(float(x) for x in np.mod(centre, 1.0)),
                label=_labels_for_atom(structure.species[atom_index], local_count, orbital_map),
            )
        )
    return tuple(orbitals)


def _orbitals_from_species_map(
    structure: CrystalStructure,
    orbital_map: Mapping[str, Sequence[str]],
    expected_count: int,
) -> tuple[Orbital, ...]:
    orbitals: list[Orbital] = []
    for atom_index, species in enumerate(structure.species):
        labels = list(orbital_map.get(species, ()))
        for label in labels:
            orbitals.append(
                Orbital(
                    atom_index=atom_index,
                    frac_position=tuple(float(x) for x in structure.frac_positions[atom_index]),
                    label=str(label),
                )
            )
    if len(orbitals) != expected_count:
        raise ValueError(
            f"orbital_map creates {len(orbitals)} orbitals for the structure, "
            f"but the Wannier Hamiltonian has {expected_count} orbitals. "
            "Provide a centres file or fix orbital_map."
        )
    return tuple(orbitals)


def load_wannier90_model(
    structure: CrystalStructure,
    wannier_dir: str | Path,
    *,
    seedname: str = "wannier90",
    orbital_map: Mapping[str, Sequence[str]] | None = None,
    centres_file: str | Path | None = None,
) -> TightBindingModel:
    """Load a labelled ``TightBindingModel`` from a Wannier90 directory."""

    root = Path(wannier_dir)
    hoppings = read_wannier90_hr(find_wannier_file(root, seedname, "_hr.dat"))
    norb = next(iter(hoppings.values())).shape[0]
    labels = {} if orbital_map is None else orbital_map

    centre_path: Path | None
    if centres_file is not None:
        centre_path = Path(centres_file)
    else:
        centre_path = next((candidate for candidate in _centres_candidates(root, seedname) if candidate.exists()), None)

    if centre_path is None:
        orbitals = _orbitals_from_species_map(structure, labels, norb)
    else:
        centres = read_wannier_centres_xyz(centre_path, structure.cell, expected_count=norb)
        orbitals = _orbitals_from_centres(structure, centres, labels)

    return TightBindingModel(cell=structure.cell.copy(), orbitals=orbitals, hoppings=hoppings)

