from __future__ import annotations

from pathlib import Path

import numpy as np

from .structures import CrystalStructure


def _parse_scale(line: str) -> float:
    fields = [float(item) for item in line.split()]
    if len(fields) != 1:
        raise ValueError("Only scalar POSCAR scale factors are supported by the release workflow.")
    if fields[0] <= 0.0:
        raise ValueError("Negative-volume POSCAR scale factors are not supported.")
    return float(fields[0])


def read_poscar(path: str | Path) -> CrystalStructure:
    """Read a VASP POSCAR/CONTCAR file into a ``CrystalStructure``."""

    poscar_path = Path(path)
    lines = [line.rstrip() for line in poscar_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < 8:
        raise ValueError(f"{poscar_path} is too short to be a POSCAR/CONTCAR file.")

    scale = _parse_scale(lines[1])
    cell = scale * np.asarray([[float(x) for x in lines[index].split()[:3]] for index in range(2, 5)], dtype=float)
    symbols = lines[5].split()
    counts = [int(item) for item in lines[6].split()]
    if len(symbols) != len(counts):
        raise ValueError("POSCAR must contain an element-symbol line followed by matching counts.")

    coord_line_index = 7
    if lines[coord_line_index].strip().lower().startswith("s"):
        coord_line_index += 1
    mode = lines[coord_line_index].strip().lower()
    nat = int(sum(counts))
    start = coord_line_index + 1
    stop = start + nat
    if len(lines) < stop:
        raise ValueError(f"POSCAR declares {nat} atoms but contains only {len(lines) - start} coordinate rows.")

    raw_positions = np.asarray([[float(x) for x in line.split()[:3]] for line in lines[start:stop]], dtype=float)
    if mode.startswith("d"):
        frac_positions = raw_positions
    elif mode.startswith("c") or mode.startswith("k"):
        cart_positions = scale * raw_positions
        frac_positions = cart_positions @ np.linalg.inv(cell)
    else:
        raise ValueError(f"Unsupported POSCAR coordinate mode {lines[coord_line_index]!r}.")

    species: list[str] = []
    for symbol, count in zip(symbols, counts):
        species.extend([str(symbol)] * int(count))
    return CrystalStructure(cell=cell, species=tuple(species), frac_positions=np.asarray(frac_positions, dtype=float))


def find_structure_file(directory: str | Path) -> Path:
    """Return CONTCAR if present, otherwise POSCAR, from a VASP directory."""

    root = Path(directory)
    for name in ("CONTCAR", "POSCAR"):
        candidate = root / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No CONTCAR or POSCAR found in {root}.")

